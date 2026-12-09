"""Compatibility entry point for tracking.mpc."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("tracking.mpc", run_name="__main__")
else:
    from tracking import mpc
    sys.modules[__name__] = mpc
