"""Compatibility entry point for sim.player."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("sim.player", run_name="__main__")
else:
    from sim import player
    sys.modules[__name__] = player
