"""Command line shared by the unified driver and both original entry points."""
import argparse
import math
from pathlib import Path
import platform
import os
import psutil

from . import __version__


def initialize(default_mode="saxs", legacy=False):
    parser = argparse.ArgumentParser(
        description="SimuScatter | coherent SAXS and SANS from MD trajectories. All q in nm^-1.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--mode", choices=("saxs", "sans", "both"), default=default_mode,
                        type=str.lower, help="contrast to calculate")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-traj", "--trajectory", help="MDTraj trajectory or single GRO/PDB")
    source.add_argument("-rld", "--reload", help="saved prefix or *_sf.npz, no FFT required")
    g = parser.add_argument_group("trajectory")
    g.add_argument("-top", "--topology", help="MDTraj topology, e.g. a GRO for an XTC")
    g.add_argument("-b", "--begin", type=int, default=0, help="first frame (zero based)")
    g.add_argument("-e", "--end", type=int, default=-1, help="exclusive stop, -1 includes last frame")
    g.add_argument("-s", "--step", type=int, default=1, help="stride through trajectory")
    g.add_argument("--box", nargs=3, type=float, metavar=("LX","LY","LZ"),
                   help="explicit orthorhombic cell dimensions in nm")
    g.add_argument("--cell", choices=("max","mean"), default="max",
                   help="common reference lengths for selected frames")
    g.add_argument("--align", choices=("x","y","z","none"), default="y",
                   help="map mean molecular director to this lab axis")
    g.add_argument("--director", nargs=3, type=float, metavar=("X","Y","Z"),
                   help="supply the cell-frame director instead of estimating it")
    g = parser.add_argument_group("density and Fourier transform")
    g.add_argument("-atoms", "--atom-data", help="neutron table, Z / symbol / signed b in fm")
    g.add_argument("--radii", help="SAXS table, Z / symbol / Gaussian width in pm")
    g.add_argument("-vox", "--voxel_size", "--voxel-size", type=float, default=.05,
                   help="target voxel edge in nm")
    g.add_argument("-pad", "--padding", type=int, default=20, help="zero padding per face, in voxels")
    g.add_argument("-win", "--fft_window", "--no-window", action="store_false", dest="fft_window",
                   help="disable the default Hamming window (legacy -win semantics)")
    g.add_argument("--keep-mean", action="store_false", dest="subtract_mean",
                   help="retain the forward term, disabling weighted mean subtraction")
    g.add_argument("-sig", "--n_sigma", type=int, default=3, help="SAXS kernel half-width in sigma")
    g.add_argument("-nt", "--fft_threads", type=int, default=1, help="FFTW threads")
    g = parser.add_argument_group("detector and post-processing")
    g.add_argument("--view", choices=("slice","projection","ewald"),
                   default="projection" if legacy else "slice", help="detector sampling geometry")
    g.add_argument("--planes", nargs="+", choices=("yz","xz","xy"), default=["yz","xz","xy"],
                   help="planes to export, first letter is vertical")
    g.add_argument("--thickness", type=float, default=0., help="full reciprocal slab width in nm^-1")
    g.add_argument("--wavelength", type=float, help="incident wavelength in nm for --view ewald")
    g.add_argument("--resolution", type=float, default=0., help="2D Gaussian blur sigma in nm^-1")
    g.add_argument("--normalization", choices=("raw","atom","volume"), default="raw",
                   help="divide intensity by atom count or effective illuminated volume")
    g.add_argument("-qmin", "--qmin", "--beamstop", type=float, default=.2,
                   help="circular central mask radius and profile lower limit")
    g.add_argument("-qmax", "--qmax", type=float, default=25., help="detector half-range and profile limit")
    g.add_argument("-qmin_filt", "--qmin-filt", type=float, help="lower 3D radial cutoff")
    g.add_argument("-qmax_filt", "--qmax-filt", type=float, help="upper 3D radial cutoff")
    g.add_argument("-int", "--interpolation", action="store_true", help="resample displayed planes")
    g.add_argument("-pts", "--points", type=int, default=201, help="points per interpolated axis")
    g = parser.add_argument_group("profiles, output and plots")
    g.add_argument("-o", "--output", help="output prefix, including any directory")
    g.add_argument("-save", "--save_npz", action="store_true",
                   help="save unfiltered 3D SF plus last unwindowed density")
    g.add_argument("-plt", "--plot_integrated", action="store_true", help="radial mean CSV and plots")
    g.add_argument("--bins", type=int, help="radial bins, automatic from q spacing if omitted")
    g.add_argument("--sector", nargs=2, type=float, metavar=("PHI","HALF_WIDTH"),
                   help="radial means in two opposite sectors, in degrees from horizontal")
    g.add_argument("--azimuth", nargs=2, type=float, metavar=("QLOW","QHIGH"),
                   help="azimuthal means in this annulus")
    g.add_argument("--angle-bins", type=int, default=180, help="azimuth bins over 360 degrees")
    g.add_argument("--powder", action="store_true", help="also average full native 3D shells")
    g.add_argument("-sym", "--symmetric", action="store_true", help="mirror-average PNGs only")
    g.add_argument("-lines", "--lines", action="store_true", help="add circular q guides")
    g.add_argument("-annotate", "--annotate", action="store_true", help="label the q guides")
    g.add_argument("-qstep", "--qstep", type=float, help="spacing of circular q guides")
    g.add_argument("-cmap", "--cmap", default="plasma", help="Matplotlib colormap")
    g.add_argument("-iim", "--image_interp", default="none", help="Matplotlib image interpolation")
    g.add_argument("--no-plots", action="store_true", help="write numerical files only")
    g.add_argument("-q", "--quietly", action="store_true", help="suppress routine messages")
    return parser


def validate(a, parser):
    for key, value in vars(a).items():
        for v in (value if isinstance(value, list) else [value]):
            if isinstance(v, float) and not math.isfinite(v):
                parser.error(f"{key} must be finite!!")
    
    if min(a.voxel_size, a.fft_threads, a.n_sigma, a.step, a.angle_bins) <= 0 or a.padding < 0:
        parser.error("Voxel size, thread count, sigma, step and angle bins must be positive, padding >= 0!!")
    
    if a.bins is not None and a.bins < 1 or a.points < 3:
        parser.error("Use at least one bin and at least three interpolation points!!")
    
    if not 0 <= a.qmin < a.qmax or min(a.resolution, a.thickness) < 0:
        parser.error("Require 0 <= qmin < qmax, resolution >= 0 and thickness >= 0!!")
    
    if (a.qmin_filt or 0) < 0 or (a.qmax_filt is not None and a.qmax_filt <= (a.qmin_filt or 0)):
        parser.error("Require 0 <= qmin_filt < qmax_filt!!")
    
    if a.view == "ewald" and (not a.wavelength or a.wavelength <= 0):
        parser.error("--view ewald requires a positive --wavelength in nm!!")
    
    if a.wavelength is not None and a.view != "ewald":
        parser.error("--wavelength is used with --view ewald!!")
    
    if a.thickness and a.view == "projection":
        parser.error("--thickness applies to slice or ewald views!!")
    
    if a.sector and not 0 < a.sector[1] <= 90:
        parser.error("Sector half-width must be in (0, 90] degrees!!")
    
    if a.azimuth and not 0 <= a.azimuth[0] < a.azimuth[1] <= a.qmax:
        parser.error("Require 0 <= QLOW < QHIGH <= qmax!!")
    
    if a.qstep is not None and a.qstep <= 0:
        parser.error("-qstep must be positive!!")
    
    if a.director and a.align == "none":
        parser.error("Choose an alignment axis when using --director!!")
    
    if a.reload and a.mode == "both" and a.reload.endswith(".npz"):
        parser.error("For both modes use the common saved prefix, without _saxs or _sans!!")

def get_platform(args):
    '''
    Return information about the platform we are running on (incase of posix/NT differences)
    '''    
    mem = psutil.virtual_memory()

    if args.quietly == False:
    
        print(f"Running on:")
        print(f"OS             : {platform.system()}")
        print(f"Architecture   : {platform.machine()}")
        print(f"Processor      : {platform.processor()}")
        print(f"Hostname       : {platform.node()}")
        print(f"Physical cores : {psutil.cpu_count(logical=False)}")
        print(f"Logical cores  : {os.cpu_count()}")
        print(f"CPU usage      : {psutil.cpu_percent(interval=1)}%")
        print(f"Total RAM      : {mem.total / 1024**3:.2f} GiB")
        print(f"Available RAM  : {mem.available / 1024**3:.2f} GiB")
        print("")

def run(args, legacy=False):
    from .fourier import compute_3d_sf, save_volume, load_volume
    from .plotting import make_plots
    from .density import get_atom_information
    from .trajectory import load_and_process_traj
    
    print("")  
    print(r"  ▄▀▀▀ ▀█▀ █▄ ▄█ █  █ ▄▀▀▀ ▄▀▀▀ ▄▀▀▄ ▀▀█▀▀ ▀▀█▀▀ █▀▀▀ █▀▀▄  ")
    print(r"   ▀▀▄  █  █ ▀ █ █  █  ▀▀▄ █    █▀▀█   █     █   █▀▀  █▀█   ")
    print(r"  ▀▀▀  ▀▀▀ ▀   ▀  ▀▀  ▀▀▀   ▀▀▀ ▀  ▀   ▀     ▀   ▀▀▀▀ ▀  ▀  ")
    print(r"  Version 0.4; R.Mandle, University of Leeds, 2023-2026 ")
    print("")
    
    get_platform(args)
    
    modes = ["saxs", "sans"] if args.mode == "both" else [args.mode]
    base = args.output or (f"simu{args.mode}_" if legacy else "simuscatter")
    traj = None if args.reload else load_and_process_traj(args)
    for mode in modes:
        if mode.lower() == 'saxs':
            print("")
            print(r"  Now running:")
            print(r"   ▄▄▄ ▀ ▄▄▄▄  ▄  ▄ ▄▀▀▀ ▄▀▀▄ ▀▄ ▄▀ ▄▀▀▀ ")                  
            print(r"  ▀▀▄▄ █ █ █ █ █  █  ▀▀▄ █▀▀█  ▄▀▄   ▀▀▄ ")                  
            print(r"  ▀▀▀  ▀ ▀ ▀ ▀  ▀▀▀ ▀▀▀  ▀  ▀ ▀   ▀ ▀▀▀  ")                  
            print("")
            
        if mode.lower() == "sans":
            print("")
            print(r"  Now running:")
            print(r"   ▄▄▄ ▀ ▄▄▄▄  ▄  ▄ ▄▀▀▀ ▄▀▀▄ █▄  █ ▄▀▀▀ ")                  
            print(r"  ▀▀▄▄ █ █ █ █ █  █  ▀▀▄ █▀▀█ █ ▀▄█  ▀▀▄ ")                  
            print(r"  ▀▀▀  ▀ ▀ ▀ ▀  ▀▀▀ ▀▀▀  ▀  ▀ ▀   ▀ ▀▀▀  ")  
            print("") 
            
        suffix = f"_{mode}" if len(modes) > 1 else ""
        prefix = base + suffix
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        
        if args.reload:
            volume = load_volume(args.reload + suffix, mode)
            
        else:
            table = args.atom_data if mode == "sans" else args.radii
            model = get_atom_information(traj.topology, mode, table, args.quietly)
            density, volume = compute_3d_sf(traj, model, args)
            if args.save_npz:
                save_volume(prefix, volume, density)
            del density, model
            
        make_plots(volume, prefix, args)
        
        if not args.quietly:
            print(f"Saved {mode.upper()} results using prefix {prefix}")
        del volume


def main(argv=None, default_mode="saxs", legacy=False):
    parser = initialize(default_mode, legacy)
    args = parser.parse_args(argv)
    validate(args, parser)
    
    try:
        run(args, legacy)
        
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
