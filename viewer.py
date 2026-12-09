"""Compatibility entry point for ui.viewer."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("ui.viewer", run_name="__main__")
else:
    from ui import viewer
    sys.modules[__name__] = viewer
