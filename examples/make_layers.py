"""Generate a small deterministic lamellar test. These are fictitious scattering sites."""
from pathlib import Path

import mdtraj as md
import numpy as np


def main():
    rng = np.random.default_rng(179)
    repeat, n_layers, rods, frames = 2.8, 6, 32, 8
    box = np.array([5.6, repeat*n_layers, 5.6])
    labels = ["H", "C", "C", "O", "C", "F"]
    # Deliberately sparse sites, not a bonded chemical model.
    offsets = np.array([-1.0, -0.82, -0.33, 0.0, 0.33, 0.79])
    top = md.Topology()
    chain = top.add_chain()
    for n in range(n_layers * rods):
        residue = top.add_residue("ROD", chain, resSeq=n+1)
        for i, label in enumerate(labels):
            top.add_atom(f"{label}{i+1}", md.element.get_by_symbol(label), residue)
    xyz = []
    for frame in range(frames):
        centers = rng.random((n_layers * rods, 3)) * box
        centers[:, 1] = (np.repeat(np.arange(n_layers), rods)+0.5) * repeat
        centers[:, 1] += rng.normal(0., .065, len(centers))
        directions = rng.normal(0., .06, centers.shape)
        directions[:, 1] = 1.
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        sites = centers[:, None, :] + directions[:, None, :] * offsets[None, :, None]
        xyz.append(sites.reshape(-1, 3))
    t = md.Trajectory(np.asarray(xyz), top, time=np.arange(frames, dtype=float),
                      unitcell_lengths=np.tile(box, (frames, 1)),
                      unitcell_angles=np.full((frames, 3), 90.))
    root = Path(__file__).parent
    t[0].save_gro(str(root / "layers.gro"))
    t.save_xtc(str(root / "layers.xtc"))


if __name__ == "__main__":
    main()
