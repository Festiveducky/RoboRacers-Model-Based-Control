"""Compatibility entry point for sim.official."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("sim.official", run_name="__main__")
else:
    from sim import official
    sys.modules[__name__] = official
