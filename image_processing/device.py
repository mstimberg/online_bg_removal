"""PyTorch device selection: CUDA, then Apple MPS, then CPU."""
import os

import torch


def get_torch_device() -> torch.device:
    if os.environ.get("BG_REMOVER_FORCE_CPU", ""):
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
