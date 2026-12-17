#!/usr/bin/env python3
"""
Compatibility entry point for simusaxs.py.
"""
from simuscatter.cli import main

if __name__ == "__main__":
    main(default_mode="saxs", legacy=True)
