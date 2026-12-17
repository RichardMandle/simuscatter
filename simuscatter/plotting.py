"""Plotting and export. Presentation choices never modify numerical data."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from .integration import compute_radial_profile, compute_azimuthal_profile, powder_profile
from .processing import detector_plane, _apply_symmetry


def _add_q_rings(ax, q1_axis, q2_axis, qstep=None, annotate=False):
    '''
    add circular q guide rings to an existing scattering plot.
    q values are assumed to be in nm^-1.
    '''
    qmax_circle = min(abs(q1_axis[0]), abs(q1_axis[-1]),
                      abs(q2_axis[0]), abs(q2_axis[-1]))

    if qstep is None:
        qstep = qmax_circle / 5.0

    if qstep <= 0:
        raise ValueError("qstep must be positive")

    for q in np.arange(qstep, qmax_circle, qstep):
        circle = patches.Circle(
            (0.0, 0.0),
            q,
            color="white",
            fill=False,
            linestyle="--",
            zorder=5
        )
        ax.add_patch(circle)

        if annotate:
            ax.annotate(
                rf"${q:.2f} \, \mathrm{{nm}}^{{-1}}$",
                (0.0, -(q + qstep / 10)),
                color="white",
                fontsize=8,
                zorder=5
            )


def _plot_image(det, output, args, log_scale):
    image = _apply_symmetry(det.intensity, args.symmetric)
    if log_scale:
        image = np.where(image > 0., image, np.nan)
    image = np.ma.masked_invalid(image)
    fig, ax = plt.subplots(figsize=(6.2, 5.4), layout="constrained")
    a, b = det.rows, det.cols
    da, db = 0.5*(a[1]-a[0]), 0.5*(b[1]-b[0])
    cmap = plt.get_cmap(args.cmap).copy()
    cmap.set_bad("#d5dadd")
    norm = LogNorm() if log_scale and image.count() else None
    im = ax.imshow(image, cmap=cmap, norm=norm, origin="lower",
                   extent=[b[0]-db, b[-1]+db, a[0]-da, a[-1]+da],
                   interpolation=args.image_interp, aspect="equal")
    if args.lines:
        _add_q_rings(ax, a, b, qstep=args.qstep, annotate=args.annotate)
    ax.set_xlabel(rf"$q_{det.plane[1]}$ / nm$^{{-1}}$")
    ax.set_ylabel(rf"$q_{det.plane[0]}$ / nm$^{{-1}}$")
    if image.count():
        fig.colorbar(im, ax=ax, shrink=.83, label="Intensity / relative units")
    else:
        ax.text(.5, .5, "No positive intensities", ha="center", transform=ax.transAxes)
    fig.savefig(output, dpi=250)
    plt.close(fig)


def save_profile(profile, prefix, args, angular=False):
    coordinate = "phi_deg" if angular else "q_nm^-1"
    columns = np.column_stack([profile.centers, profile.mean, profile.counts,
                               profile.total, profile.edges[:-1], profile.edges[1:]])
    np.savetxt(f"{prefix}.csv", columns, delimiter=",", comments="",
               header=coordinate + ",I_mean,count,I_sum,bin_left,bin_right",
               fmt=["%.10g","%.10g","%d","%.10g","%.10g","%.10g"])
    if args.no_plots:
        return
    for log in (False, True):
        use = np.isfinite(profile.mean)
        if log:
            use &= profile.mean > 0
        fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
        if np.any(use):
            # Skip empty samples in the line plot. Keep their counts and NaNs in CSV.
            ax.plot(profile.centers[use], profile.mean[use], color="#165f80",
                    lw=1.25, marker=".", markersize=3.5)
            if log:
                ax.set_yscale("log")
        else:
            ax.text(.5, .5, "No valid samples", ha="center", transform=ax.transAxes)
        ax.set_xlabel(r"$\phi$ / degrees" if angular else r"$q$ / nm$^{-1}$")
        ax.set_ylabel("Mean intensity / relative units")
        ax.set_xlim(profile.edges[0], profile.edges[-1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        suffix = "_log" if log else ""
        fig.savefig(f"{prefix}{suffix}.png", dpi=250)
        plt.close(fig)


def make_plots(volume, prefix, args):
    """All reductions operate on an immutable, unfiltered input volume."""
    meta = {"calculation": volume.metadata, "rotation_cell_to_lab": volume.rotation.tolist(),
            "processing": vars(args), "planes": {}}
    for plane in args.planes:
        det = detector_plane(volume, plane, args)
        label = f"{prefix}_{plane}"
        np.savetxt(f"{label}.csv", det.intensity, delimiter=",", fmt="%.10g")
        # Axes and true |q| permit correct reuse even for a curved detector.
        np.savez(f"{label}.npz", intensity=det.intensity, q_row=det.rows,
                 q_col=det.cols, q=det.q, plane=plane)
        meta["planes"][plane] = dict(row_axis=plane[0], column_axis=plane[1],
                                    rows=len(det.rows), cols=len(det.cols),
                                    valid=int(np.isfinite(det.intensity).sum()))
        if not args.no_plots:
            _plot_image(det, f"{label}.png", args, False)
            _plot_image(det, f"{label}_log.png", args, True)
        if args.plot_integrated or args.sector:
            profile = compute_radial_profile(det, args.qmin, args.qmax, args.bins, args.sector)
            save_profile(profile, f"{label}_integrated", args)
        if args.azimuth:
            profile = compute_azimuthal_profile(det, *args.azimuth, bins=args.angle_bins)
            save_profile(profile, f"{label}_azimuthal", args, angular=True)
    if args.powder:
        save_profile(powder_profile(volume, args), f"{prefix}_powder", args)
    Path(f"{prefix}_settings.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf8")
