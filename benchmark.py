"""Compatibility entry point for validation.benchmark."""
import sys

if __name__ == "__main__":
    from runpy import run_module
    run_module("validation.benchmark", run_name="__main__")
else:
    from validation import benchmark
    sys.modules[__name__] = benchmark
