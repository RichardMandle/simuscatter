#!/usr/bin/env python3
"""
This is the unified SAXS and SANS entry point.

example:
python simuscatter.py -top confout.gro -traj simusaxs_traj.trr -pad 200 -nt 4 --mode both -plt -o test/ --wavelength 4 --view ewald

help:
python simuscatter.py -h
"""
from simuscatter.cli import main

if __name__ == "__main__":
    main()
