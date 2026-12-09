"""Compatibility entry point for localization.mapping."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("localization.mapping", run_name="__main__")
else:
    from localization import mapping
    sys.modules[__name__] = mapping
