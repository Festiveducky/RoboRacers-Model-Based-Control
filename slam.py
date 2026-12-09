"""Compatibility entry point for localization.core."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("localization.core", run_name="__main__")
else:
    from localization import core
    sys.modules[__name__] = core
