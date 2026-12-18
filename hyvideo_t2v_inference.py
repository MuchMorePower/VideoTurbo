"""Single-prompt entry point using the same seven patterns as VBench."""

import runpy

if __name__ == "__main__":
    runpy.run_module("hyvideo_t2v_vbench", run_name="__main__")
