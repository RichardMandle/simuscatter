"""Trajectory selection, unit cells and the sample-to-detector rotation."""
from dataclasses import dataclass
import warnings

import mdtraj as md
import numpy as np


@dataclass
class PreparedTrajectory:
    xyz: np.ndarray          # selected, rescaled Cartesian coordinates in nm
    topology: md.Topology
    lengths: np.ndarray      # orthorhombic cell used for the FFT
    rotation: np.ndarray     # cell -> laboratory, acting on column vectors
    frames: range


def rotation_matrix_from_vectors(vec1, vec2):
    """
    rotation taking vec1 to vec2, including parallel/antiparallel cases.
    """
    a = np.array(vec1, dtype=float, copy=True)
    b = np.array(vec2, dtype=float, copy=True)
    
    if not np.all(np.isfinite([a, b])) or min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-12:
        raise ValueError("Alignment requires two finite, nonzero vectors!!")
    
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.clip(np.dot(a, b), -1.0, 1.0)
    ssq = np.dot(v, v)
    
    if ssq < 1e-14:
        if c > 0:
            return np.eye(3)
        trial = np.eye(3)[np.argmin(np.abs(a))]
        axis = np.cross(a, trial)
        axis /= np.linalg.norm(axis)
        
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    kmat = np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])
                     
    return np.eye(3) + kmat + kmat @ kmat * ((1.0 - c) / ssq)


def get_director(traj):
    """
    get the nematic director (so we can have "aligned" frames).
    this is the sign-invariant mean axis for all selected frames, one molecule per residue.
    """
    groups = [[a.index for a in res.atoms] for res in traj.topology.residues
              if res.n_atoms >= 2]
              
    if not groups:
        raise ValueError("No molecular axes available. Use --align none or --director X Y Z!!")
    
    axes = md.compute_directors(traj, indices=groups).reshape(-1, 3)
    
    if not np.isfinite(axes).all():
        raise ValueError("Invalid inertia axes. Check atom types, or use --align none.")
    
    # the largest eigenvector of <u u^T> is also that of the nematic Q tensor.
    # this is eqivilent to how its implemented in mdtraj
    eigenvalues, basis = np.linalg.eigh(axes.T @ axes / len(axes))
    
    if eigenvalues[-1] - eigenvalues[-2] < 0.03:
        warnings.warn("Weakly defined mean director. Consider --align none or --director!!")
    
    director = basis[:, -1]
    
    return director if director[np.argmax(abs(director))] >= 0 else -director


def compute_rescaling_factors(lengths, reference="max", warn_threshold=0.03):
    """
    map selected frames to a common box, retaining the original max option.
    """
    ref = lengths.max(axis=0) if reference == "max" else lengths.mean(axis=0)
    spread = np.ptp(lengths, axis=0) / lengths.mean(axis=0)
    
    if np.any(spread > warn_threshold):
        warnings.warn(f"Unit-cell ranges {spread*100} % exceed 3% on at least one axis. "
                      "Rescaling may affect peak positions and widths!!")
                      
    return ref, ref / lengths


def load_and_process_traj(args):
    opts = {"top": args.topology} if args.topology else {}
    traj = md.load(args.trajectory, **opts)
    stop = None if args.end == -1 else args.end
    frames = range(len(traj))[args.begin:stop:args.step]
    
    if not frames:
        raise ValueError("No frames selected. Check -b, -e and -s!!")
        
    if len(frames) != len(traj):
        traj = traj[args.begin:stop:args.step]
        
    if not np.isfinite(traj.xyz).all():
        raise ValueError("Trajectory contains non-finite coordinates!!")
        
    if args.box is not None:
        lengths = np.broadcast_to(np.asarray(args.box, float), (len(traj), 3))
        
    else:
        if traj.unitcell_lengths is None:
            raise ValueError("A periodic cell is required. Supply --box LX LY LZ in nm!!")
        
        if not np.allclose(traj.unitcell_angles, 90., atol=1e-3):
            raise ValueError("This version requires an orthorhombic cell!! "
                             "Supply an equivalent orthorhombic trajectory for a skew cell.")
        
        lengths = np.asarray(traj.unitcell_lengths, dtype=float)
        
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Unit-cell lengths must be finite and positive!!")
        
    rotation = np.eye(3)
    
    if args.align != "none":
        axis = np.eye(3)["xyz".index(args.align)]
        director = get_director(traj) if args.director is None else np.array(args.director)
        rotation = rotation_matrix_from_vectors(director, axis)
        
        if not args.quietly:
            print(f"Mean or supplied director {director} -> {args.align}")
    
    # leave the periodic box in its own axes - rotate the reciprocal-space readout.
    ref, factors = compute_rescaling_factors(lengths, args.cell)
    traj.xyz *= factors[:, None, :]
    
    if not args.quietly:
        print("Trajectory information:")
        print(f"{len(frames)} frames, {traj.n_atoms} atoms, reference cell ({args.cell}) {ref} nm")
        print("")
        
    return PreparedTrajectory(traj.xyz, traj.topology, ref, rotation, frames)
