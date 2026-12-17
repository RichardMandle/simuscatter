"""Shared, frame-wise FFTW calculation and reloadable unfiltered volumes."""
from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import numpy as np
from numba import njit
import psutil
import pyfftw
from tqdm import tqdm

from . import __version__


@dataclass
class Volume:
    sf: np.ndarray
    axes: tuple
    rotation: np.ndarray
    metadata: dict


@njit(cache=True)
def accumulate_power_spectrum(ft_flat, sf_flat):
    """
    accumulate |F|^2 directly into the flat array without a 3D temporary.
    saves memory, speed (njitt-ed)
    """
    for i in range(ft_flat.size):
        re = ft_flat[i].real
        im = ft_flat[i].imag
        sf_flat[i] += re * re + im * im


def hamming_window(shape):
    return (np.hamming(shape[0]).astype(np.float32)[:, None, None] *
            np.hamming(shape[1]).astype(np.float32)[None, :, None] *
            np.hamming(shape[2]).astype(np.float32)[None, None, :])


def prepare_for_fft(grid, out, window, window_sum, subtract_mean):
    """
    Subtract the window-weighted spatial mean from the unpadded cell.
    """
    
    if subtract_mean:
        if window is None:
            mean = grid.mean(dtype=np.float64)
        else:
            mean = np.einsum("ijk,ijk->", grid, window, dtype=np.float64) / window_sum
        np.subtract(grid, mean, out=out)
    else:
        out[:] = grid
        
    if window is not None:
        out *= window


def compute_3d_sf(traj, model, args):
    """
    average per-frame power in the cell frame. Reuse buffers and the FFT plan.
    """
    
    lengths = traj.lengths
    shape = np.maximum(np.ceil(lengths / args.voxel_size).astype(int), 2)
    step = lengths / shape
    pad = args.padding
    padded_shape = tuple(int(n + 2 * pad) for n in shape)
    
    # includes both complex64 FFTW arrays, accumulator, shift and density/window.
    n, npad = int(np.prod(shape)), int(np.prod(padded_shape))
    estimate = (traj.xyz.nbytes + 8*n + 24*npad) * 1.2
    
    if estimate > psutil.virtual_memory().available:
        warnings.warn(f"FFT working memory estimate {estimate/2**30:.2f} GiB exceeds available RAM.")
    
    if not args.quietly:
        print("3D Structure Factor Information:")
        print(f"Grid {shape} -> {padded_shape}, voxel {step} nm, ~{estimate/2**30:.2f} GiB")
        print(f"Native 2π/L {2*np.pi/lengths} nm^-1, Nyquist {np.pi/step} nm^-1")
        print("")

    axes = tuple(np.fft.fftshift(np.fft.fftfreq(n, d=dx) * 2 * np.pi)
                 for n, dx in zip(padded_shape, step))
                 
    grid = np.zeros(shape, np.float32)
    
    window = hamming_window(shape) if args.fft_window else None
    window_sum = window.sum(dtype=np.float64) if window is not None else float(n)
    
    w2 = np.einsum("ijk,ijk->", window, window, dtype=np.float64) if window is not None else n
    
    kernels = model.prepare(step, args.n_sigma)
    
    density_padded = pyfftw.empty_aligned(padded_shape, dtype="complex64")
    
    ft_density = pyfftw.empty_aligned(padded_shape, dtype="complex64")
    fft_object = pyfftw.FFTW(
        density_padded, ft_density, axes=(0, 1, 2), direction="FFTW_FORWARD",
        flags=("FFTW_MEASURE",), threads=args.fft_threads
    )
    inner = tuple(slice(pad, pad + n) for n in shape)
    
    sf_accum = np.zeros(padded_shape, dtype=np.float32)
    
    sf_flat, ft_flat = sf_accum.ravel(), ft_density.ravel()
    
    print("Processing Trajectory Frames. Progress:")
    for frame in tqdm(traj.xyz, desc=model.mode.upper(), disable=args.quietly, dynamic_ncols=True):
        model.deposit(grid, frame, step, kernels)
        density_padded.fill(0)
        prepare_for_fft(grid, density_padded.real[inner], window, window_sum, args.subtract_mean)
        fft_object()
        
        # remove single-precision rounding at the one exact zero-frequency sample.
        if args.subtract_mean:
            ft_density[0, 0, 0] = 0
        accumulate_power_spectrum(ft_flat, sf_flat)
        
    print("")
    sf_accum /= len(traj.xyz) 
    
    del fft_object, density_padded, ft_density, ft_flat, sf_flat, window
    
    metadata = dict(version=__version__, mode=model.mode, frames=len(traj.xyz),
                    selection=[traj.frames.start, traj.frames.stop, traj.frames.step],
                    atoms=len(model.names), cell_nm=lengths.tolist(), voxel_nm=step.tolist(),
                    cell_reference=args.cell, pad=pad, n_sigma=args.n_sigma,
                    window="hamming" if args.fft_window else "none",
                    subtract_mean=args.subtract_mean, effective_volume_nm3=float(np.prod(step)*w2),
                    atom_table=str(model.path), atom_data=model.path.read_text(encoding="utf-8-sig"),
                    grid_weights="electrons" if model.mode == "saxs" else "fm",
                    orientation="cell", align=args.align, trajectory=str(args.trajectory),
                    topology=str(args.topology) if args.topology else None)
    
    return grid, Volume(np.fft.fftshift(sf_accum), axes, traj.rotation, metadata)


def save_volume(prefix, volume, density):
    """
    keep legacy NPZ keys from simusaxs. 
    
    the density is the last, unwindowed frame.
    """
    qx, qy, qz = volume.axes
    np.savez(f"{prefix}_sf.npz", sf=volume.sf, qx=qx, qy=qy, qz=qz,
             rotation=volume.rotation, metadata=json.dumps(volume.metadata))
    label = "edensity" if volume.metadata["mode"] == "saxs" else "ndensity"
    np.savez(f"{prefix}_{label}.npz", array=density, voxel_nm=volume.metadata["voxel_nm"])


def load_volume(prefix, mode):
    """
    read new or old *_sf.npz files. No last-frame density file is needed.
    """
    
    path = str(prefix)
    
    if not path.endswith(".npz"):
        path += "_sf.npz"
        
    with np.load(Path(path), allow_pickle=False) as data:
        if not {"sf", "qx", "qy", "qz"}.issubset(data.files):
            raise ValueError("Expected an *_sf.npz with sf, qx, qy and qz.")
            
        sf = data["sf"]
        axes = tuple(data[key].astype(float) for key in ("qx", "qy", "qz"))
        rotation = data["rotation"] if "rotation" in data else np.eye(3)
        meta = json.loads(data["metadata"].item()) if "metadata" in data else {}
    
    if sf.shape != tuple(map(len, axes)) or any(len(q) < 2 or np.any(np.diff(q) <= 0) for q in axes):
        raise ValueError(f"Inconsistent volume or q axes in {path}!!")
    
    if not meta:
        warnings.warn("Legacy SF. Lets assumesaved axes are already aligned. Prior filtering "
                      "or windowing cannot be undone.")
        meta = {"mode": mode, "legacy": True}
    
    if meta["mode"] != mode:
        raise ValueError(f"{path} contains {meta['mode'].upper()} data. Select the matching mode.")
    
    return Volume(sf, axes, rotation, meta)
