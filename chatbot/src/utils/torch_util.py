import gc
from typing import Any

import torch


def release_torch_memory(loaded: Any) -> None:
    r"""Drop references to loaded models and return cached device memory.

    Safe to call for CPU-only runs; CUDA/MPS cache flush runs when available.
    """
    del loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def get_device() -> torch.device:
    r"""Get the device to use for torch.

    Returns:
        torch.device: The device to use for torch.

    Raises:
        RuntimeError: If no device is available.

    Examples:
        >>> get_device()
        torch.device('cuda')
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')
