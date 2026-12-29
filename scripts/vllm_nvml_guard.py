"""Run the vLLM CLI on a machine where one GPU's NVML handle is broken.

Since a reboot (2026-11-09) NVML returns "Unknown Error" for GPU 0, and
vLLM's device-homogeneity check enumerates every GPU at import, so it dies
even when CUDA_VISIBLE_DEVICES selects a healthy card.  This wrapper lets a
failing handle query fall back to a healthy card's handle; it only affects
that enumeration (the served cards are healthy).  Nothing in the conda
environment is modified.

Usage: <vllm env python> scripts/vllm_nvml_guard.py serve MODEL [args...]
"""
import sys

import vllm.third_party.pynvml as nvml

_original = nvml.nvmlDeviceGetHandleByIndex


def _guarded(index):
    try:
        return _original(index)
    except nvml.NVMLError:
        for other in range(nvml.nvmlDeviceGetCount()):
            if other == index:
                continue
            try:
                return _original(other)
            except nvml.NVMLError:
                continue
        raise


nvml.nvmlDeviceGetHandleByIndex = _guarded

if __name__ == "__main__":
    # vLLM starts its engine with multiprocessing "spawn", which re-imports
    # this file in the child; only the parent may run the CLI.
    from vllm.entrypoints.cli.main import main

    sys.argv = ["vllm", *sys.argv[1:]]
    sys.exit(main())
