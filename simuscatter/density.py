"""
the two contrast models. 
grids contain integrated weights per voxel.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from numba import njit


DATA = Path(__file__).resolve().parent / "data"


def data_path(mode, override=None):
    if override:
        return Path(override).expanduser().resolve()
    root = DATA.parent.parent
    if mode == "sans":
        filename = "neutron_scattering_lengths.txt"
        candidates = [root / filename, DATA / filename]
    else:
        filename = "atomic_radii.txt"
        candidates = [root / filename, Path.home() / "py_files/simusaxs" / filename,
                      Path.home() / "code/simusaxs" / filename, DATA / "gaussian_widths_pm.txt"]
    return next(p for p in candidates if p.is_file())


def read_atom_data(path, mode):
    """
    original slash-separated tables. 
    SAXS widths in pm
    coherent netron scattering (b) is SIGNED, in fm.
    """
    
    table = {}
    
    with path.open(encoding="utf-8-sig") as fp:
        for line_no, raw in enumerate(fp, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                z, name, value = [x.strip() for x in line.split("/")][:3]
                name = name.upper()
                z, value = int(z), float(value)
                
                if (not re.fullmatch("[A-Z]{1,2}", name) or name in table or z < 1
                        or not np.isfinite(value) or (mode == "saxs" and value <= 0)):
                    raise ValueError
                    
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no} invalid or duplicate Z / symbol / value!!") from exc
            table[name] = (z, value)
            
    if not table:
        raise ValueError(f"No atomic data in {path}")
        
    if mode == "saxs" and "H" in table:
        table.setdefault("D", table["H"])
        
    return table


def _atom_symbol(atom, known):
    """
    recognise the original GRO file conventions and keep explicit D labels.
    """
    
    name = str(atom.name).strip().upper()
    inferred = (getattr(atom.element, "symbol", "") or "").upper()
    token = re.sub(r"\d", "", name)
    
    if token in ("D", "CL", "BR", "SI"):
        symbol = token
        
    elif inferred not in ("", "VS", "X"):
        symbol = inferred
        
    else:
        symbol = token
        
    if symbol not in known:
        raise ValueError(f"No data for {atom} (name {name}, inferred {inferred}, "
                         f"requested {symbol}). Check the topology and atom table!!")
    
    return symbol

@dataclass
class DensityModel:
    mode: str
    path: Path
    names: list
    weights: np.ndarray
    widths: dict
    groups: dict

    def prepare(self, step, n_sigma):
    
        if self.mode == "saxs":
            return [(ids, make_gaussian_kernel(self.widths[name], self.weights[ids[0]],
                                                step, n_sigma))
                    for name, ids in self.groups.items()]
        
        return []

    def deposit(self, grid, xyz, step, kernels):
        grid.fill(0.)
        
        if self.mode == "sans":
            update_neutron_density(grid, xyz, self.weights, np.zeros(3), step)
        else:
            for indices, kernel in kernels:
                update_electron_density(grid, xyz, indices, step, kernel)


def get_atom_information(topology, mode, override=None, quiet=False):
    
    path = data_path(mode, override)
    table = read_atom_data(path, mode)
    names = [_atom_symbol(atom, table) for atom in topology.atoms]
    components = Counter(names)
    
    if not quiet:
        print("3D Density Information:")
        print(f"{mode.upper()} atom table: {path}")
        print("Atoms: " + ", ".join(f"{k}={n}" for k, n in sorted(components.items())))
        print("")
        
    weights = np.array([table[k][int(mode == "sans")] for k in names], dtype=np.float64)
    widths = {k: table[k][1] / 1000. for k in components} if mode == "saxs" else {}
    symbols = np.asarray(names)
    groups = {k: np.flatnonzero(symbols == k) for k in components}
    
    return DensityModel(mode, path, names, weights, widths, groups)


@njit(cache=True)
def update_neutron_density(neutron_density, frame, weights, origin, delta_x):
    """
    deposit signed b (fm) by trilinear cloud-in-cell weighting.

    the 8 coefficients sum to 1, conserving each atom's coherent scattering
    length. we periodically wrap edge voxels, as in the <<simusaxs>> grid method.
    """
    nx, ny, nz = neutron_density.shape
    for a in range(frame.shape[0]):
        x = (frame[a, 0] - origin[0]) / delta_x[0]
        y = (frame[a, 1] - origin[1]) / delta_x[1]
        z = (frame[a, 2] - origin[2]) / delta_x[2]

        ix = int(np.floor(x))
        iy = int(np.floor(y))
        iz = int(np.floor(z))
        fx = x - ix
        fy = y - iy
        fz = z - iz
        b = weights[a]
        for dx in range(2):
            wx = (1.0 - fx) if dx == 0 else fx
            i = (ix + dx) % nx
            for dy in range(2):
                wy = (1.0 - fy) if dy == 0 else fy
                j = (iy + dy) % ny
                for dz in range(2):
                    wz = (1.0 - fz) if dz == 0 else fz
                    k = (iz + dz) % nz
                    neutron_density[i, j, k] += b * wx * wy * wz


def make_gaussian_kernel(atom_radius, electrons, resolution, n_sigma):
    """
    cache separable Gaussian stencils at sub-voxel offsets. Sigma is in nm.

    each full 3D kernel integrates to Z, including the outermost grid planes.
    rounding a displacement to 1/128 voxel avoids snapping atoms to nodes.
    """
    half = max(1, int(np.ceil(n_sigma * atom_radius / min(resolution))))
    x = np.arange(-half, half + 1, dtype=float)
    offsets = np.linspace(-0.5, 0.5, 129)
    r = (x[None, None, :] - offsets[None, :, None]) * np.asarray(resolution)[:, None, None]
    r2 = (r / atom_radius) ** 2
    kernel = np.exp(-0.5 * (r2 - r2.min(axis=2, keepdims=True)))
    kernel /= kernel.sum(axis=2, keepdims=True)
    kernel[0] *= electrons
    
    return kernel.astype(np.float32)


@njit(cache=True)
def update_electron_density(grid, frame, indices, step, kernel):
    """
    periodic Gaussian deposition with one cached kernel per element.
    """
    width = kernel.shape[2]
    half = width // 2
    centers = np.empty(3, dtype=np.int64)
    bins = np.empty(3, dtype=np.int64)
    
    for a in indices:
        for axis in range(3):
            pos = frame[a, axis] / step[axis]
            center = int(np.floor(pos + 0.5))
            centers[axis] = center - half
            bins[axis] = min(128, max(0, int(np.rint((pos - center + 0.5) * 128))))
        
        for i in range(width):
            ix = (centers[0] + i) % grid.shape[0]
            wx = kernel[0, bins[0], i]
            
            for j in range(width):
                iy = (centers[1] + j) % grid.shape[1]
                wxy = wx * kernel[1, bins[1], j]
                
                for k in range(width):
                    iz = (centers[2] + k) % grid.shape[2]
                    grid[ix, iy, iz] += wxy * kernel[2, bins[2], k]
