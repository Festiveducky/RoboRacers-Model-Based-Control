"""Compatibility entry point for sim.turn_calibration."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("sim.turn_calibration", run_name="__main__")
else:
    from sim import turn_calibration
    sys.modules[__name__] = turn_calibration
