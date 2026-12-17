"""
count-aware 2D averages and a separate 3D powder average.
"""
from dataclasses import dataclass

import numpy as np

from .processing import normalization_factor


@dataclass
class Profile:
    edges: np.ndarray
    mean: np.ndarray
    counts: np.ndarray
    total: np.ndarray

    @property
    def centers(self):
        return 0.5 * (self.edges[1:] + self.edges[:-1])


def _edges(lo, hi, step, bins):
    if hi <= lo:
        raise ValueError("The upper profile limit must exceed the lower limit.")
    n = bins or max(1, int(np.ceil((hi - lo) / step - 1e-9)))
    return np.linspace(lo, hi, n + 1)


def _profile(edges, total, counts):
    mean = np.full(len(counts), np.nan)
    np.divide(total, counts, where=counts > 0, out=mean)
    total = total.astype(float)
    total[counts == 0] = np.nan
    return Profile(edges, mean, counts, total)


def _bin(values, weights, edges):
    valid = np.isfinite(weights) & np.isfinite(values)
    counts = np.histogram(values[valid], edges)[0]
    total = np.histogram(values[valid], edges, weights=weights[valid].astype(float))[0]
    return _profile(edges, total, counts)


def azimuth(detector):
    """
    degrees anticlockwise from the horizontal (+column) q axis.
    """
    return np.degrees(np.arctan2(detector.rows[:, None], detector.cols[None, :])) % 360.


def compute_radial_profile(detector, qmin, qmax, bins=None, sector=None):
    """
    paired sectors about azimuth phi and phi + 180 degrees, or a full ring.
    """
    step = min(detector.rows[1]-detector.rows[0], detector.cols[1]-detector.cols[0])
    
    # restrict means to the largest circle inside the available detector.
    bound = min(detector.rows[-1], detector.cols[-1])
    
    if np.isfinite(detector.q).any():
        # curved slices can have |q| > q_perp. Use the inscribed radius.
        delta = np.hypot(detector.rows[:, None], detector.cols[None, :])
        within = (delta <= bound + 1e-9) & np.isfinite(detector.q)
        
        if within.any():
            bound = max(bound, float(detector.q[within].max()))
            
    edges = _edges(qmin, min(qmax, bound), step, bins)
    image = detector.intensity
    
    if sector is not None:
        center, half = sector
        distance = abs((azimuth(detector) - center + 90.) % 180. - 90.)
        image = np.where((distance <= half) & (detector.q > 0), image, np.nan)
    return _bin(detector.q, image, edges)


def compute_azimuthal_profile(detector, qlo, qhi, bins=180):
    ring = (detector.q >= qlo) & (detector.q <= qhi) & (detector.q > 0)
    return _bin(azimuth(detector)[ring], detector.intensity[ring], np.linspace(0., 360., bins+1))


def powder_profile(volume, args):
    """
    spherical shell average on the native 3D grid, before any detector operations.
    """
    
    axes = volume.axes
    hi = min(args.qmax, *(min(abs(q[0]), abs(q[-1])) for q in axes))
    
    if args.qmax_filt is not None:
        hi = min(hi, args.qmax_filt)
        
    lo = max(args.qmin, args.qmin_filt or 0.)
    step = min((q[-1]-q[0]) / (len(q)-1) for q in axes)
    edges = _edges(lo, hi, step, args.bins)
    total, counts = np.zeros(len(edges)-1), np.zeros(len(edges)-1, dtype=np.int64)
    x, y, z = axes
    yz2 = y[:, None]**2 + z[None, :]**2
    
    for qx, image in zip(x, volume.sf):
        if abs(qx) > hi:
            continue
            
        radius = np.sqrt(qx*qx + yz2)
        valid = (radius >= lo) & (radius <= hi) & np.isfinite(image)
        counts += np.histogram(radius[valid], edges)[0]
        total += np.histogram(radius[valid], edges, weights=image[valid].astype(float))[0]
    
    return _profile(edges, total / normalization_factor(volume, args.normalization), counts)
