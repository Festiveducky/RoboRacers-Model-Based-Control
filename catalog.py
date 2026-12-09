"""Compatibility entry point for ui.catalog."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("ui.catalog", run_name="__main__")
else:
    from ui import catalog
    sys.modules[__name__] = catalog
