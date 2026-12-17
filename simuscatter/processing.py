"""Read a detector plane from an unfiltered, FFT-shifted 3D intensity."""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class Detector:
    plane: str
    rows: np.ndarray
    cols: np.ndarray
    q: np.ndarray
    intensity: np.ndarray


def band_pass_filter_q(qmag, qmin=None, qmax=None):
    """Mask in physical q coordinates, independent of odd/even FFT sizes."""
    good = np.isfinite(qmag)
    if qmin is not None:
        good &= qmag >= qmin
    if qmax is not None:
        good &= qmag <= qmax
    return good


def _symmetric_axis(limit, spacing):
    extent = int(np.floor(limit / spacing + 1e-7))
    return np.arange(-extent, extent + 1, dtype=float) * spacing


def _sample(volume, lab, dq, zero):
    # R takes cell vectors to lab vectors, so sample at R.T @ q_lab.
    # physical zero is at floor(N/2) for both odd and even fftshift arrays.
    indices = np.empty((3, *np.broadcast_shapes(*(np.shape(v) for v in lab))), dtype=float)
    
    for i, axis in enumerate(volume.axes):
        value = sum(volume.rotation[j, i] * lab[j] for j in range(3))
        idx = value / dq[i] + zero[i]
        # DO NOT reject a point on a face because of numerical round-off.
        indices[i] = np.where((idx >= -1e-5) & (idx <= len(axis)-1+1e-5),
                              np.clip(idx, 0, len(axis)-1), -1.)
                              
    return map_coordinates(volume.sf, indices, output=np.float64, order=1,
                           mode="constant", cval=np.nan, prefilter=False)


def _blur(image, sigma, steps):
    if sigma <= 0:
        return image
    # normalise at edges and near unavailable points. a mask is never a zero or it 
    # causes problems when we logscale
    
    valid = np.isfinite(image)
    widths = sigma / np.asarray(steps)
    weight = gaussian_filter(valid.astype(float), widths)
    intensity = gaussian_filter(np.where(valid, image, 0.), widths)
    return np.divide(intensity, weight, out=np.full_like(image, np.nan),
                     where=valid & (weight > 0))


def _apply_symmetry(image, symmetric=False):
    """
    average reflections ONLY for rendering. 
    The calculated/measured array stays intact.
    """
    
    if not symmetric:
        return image
        
    views = np.stack([image, image[::-1], image[:, ::-1], image[::-1, ::-1]])
    n = np.isfinite(views).sum(axis=0)
    
    return np.divide(np.nansum(views, axis=0), n, out=np.full_like(image, np.nan),
                     where=(n > 0) & np.isfinite(image))


def normalization_factor(volume, choice):
    if choice == "raw":
        return 1.
    key = {"volume": "effective_volume_nm3", "atom": "atoms"}[choice]
    
    if key not in volume.metadata:
        raise ValueError(f"Cannot normalise this legacy SF by {choice}. Use --normalization raw.")
    return float(volume.metadata[key])


def detector_plane(volume, plane, args):
    """
    rows and columns follow the yz/xz/xy convention, in units of Q = nm^-1.

    sample only the planes needed, avoiding interpolation of a second full cube (speed)
    """
    row, col = ("xyz".index(letter) for letter in plane)
    beam = 3 - row - col
    zero = np.array([np.argmin(abs(q)) for q in volume.axes])
    dq = np.array([(q[-1]-q[0]) / (len(q)-1) for q in volume.axes])
    
    if not all(np.allclose(q, (np.arange(len(q))-z)*d, rtol=2e-5, atol=1e-7)
               for q, z, d in zip(volume.axes, zero, dq)):
        raise ValueError("Expected uniformly sampled, FFT-shifted q axes containing zero!!")
    
    # reciprocal spacing of one native pixel along each rotated unit vector.
    steps = 1. / np.linalg.norm(volume.rotation / dq[None, :], axis=1)
    bounds = np.array([max(abs(q[0]), abs(q[-1])) for q in volume.axes])
    limits = abs(volume.rotation) @ bounds
    limit = min(args.qmax, limits[row], limits[col])
    
    if limit < args.qmax - 1e-6:
        warnings.warn(f"Detector field limited to ±{limit:.3g} nm^-1 by the FFT grid.")
    
    if args.interpolation:
        rows = cols = np.linspace(-limit, limit, args.points)
    else:
        rows, cols = (_symmetric_axis(limit, steps[i]) for i in (row, col))
    
    if min(len(rows), len(cols)) < 2:
        raise ValueError("No resolved detector plane!! Increase -qmax or -pad, or use -int.")
    
    lab = [None] * 3
    lab[row], lab[col] = rows[:, None], cols[None, :]
    qperp2 = lab[row]**2 + lab[col]**2
    qcentre = np.zeros_like(qperp2)
    
    if args.view == "ewald":
        k = 2 * np.pi / args.wavelength
        # Forward branch for q = k_out - k_in and incident beam along +axis.
        qcentre = -qperp2 / (k + np.sqrt(np.maximum(0., k*k - qperp2)))
        qcentre[qperp2 > k*k] = np.nan
    radius = np.sqrt(qperp2 + qcentre**2)
    
    if args.view == "projection":
        if np.allclose(volume.rotation, np.eye(3)):
            offsets = volume.axes[beam]
        else:
            offsets = _symmetric_axis(limits[beam], steps[beam])
    elif args.thickness > 0:
        half = args.thickness / 2
        n = max(1, int(np.ceil(half / steps[beam])))
        offsets = np.linspace(-half, half, 2*n + 1)
    else:
        offsets = [0.]

    total = np.zeros_like(radius)
    weights = np.zeros_like(radius)
    for index, offset in enumerate(offsets):
        lab[beam] = qcentre + offset
        qmag = np.sqrt(qperp2 + lab[beam]**2)
        selected = band_pass_filter_q(qmag, args.qmin_filt, args.qmax_filt)
        if not np.any(selected):
            continue
        values = _sample(volume, lab, dq, zero)
        selected &= np.isfinite(values)
        weight = 1.
        if args.thickness and index in (0, len(offsets)-1):
            weight = 0.5  # trapezoidal mean across the requested slab
        total[selected] += values[selected] * weight
        weights[selected] += weight
    total[weights == 0] = np.nan
    if args.view != "projection":
        np.divide(total, weights, where=weights > 0, out=total)
    total /= normalization_factor(volume, args.normalization)
    total = _blur(total, args.resolution, (rows[1]-rows[0], cols[1]-cols[0]))
    # -qmin is a circular stop in the displayed detector, never a cross.
    total[radius < args.qmin] = np.nan
    if not np.any(np.isfinite(total)):
        raise ValueError(f"No valid pixels in {plane}. Check q limits, wavelength and filters.")
    return Detector(plane, rows, cols, radius, total)
