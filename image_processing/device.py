"""PyTorch device selection: CUDA, then Apple MPS, then CPU."""
import os

import psutil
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

def get_device_info() -> dict[str, str]:
    device_info = {}
    try:
        device = get_torch_device()
        device_info["type"] = device.type
        if device.type == "cuda":
            device_info["max_memory"] = torch.cuda.mem_get_info(device)[1]
            device_info["name"] = torch.cuda.get_device_name(device)
        elif device.type == "mps":
            device_info["max_memory"] = torch.mps.recommended_max_memory(device)
        else:
            device_info["logical_cores"] = psutil.cpu_count()
            device_info["max_memory"] = psutil.virtual_memory().total
    except Exception as ex:
        print("Error while getting device information: ", str(ex))

    return device_info