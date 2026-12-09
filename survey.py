"""Compatibility entry point for sim.survey."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("sim.survey", run_name="__main__")
else:
    from sim import survey
    sys.modules[__name__] = survey
