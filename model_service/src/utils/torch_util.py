import torch


def get_device() -> torch.device:
    r"""Get the device to use for torch.

    Returns:
        torch.device: CUDA when available, otherwise MPS, otherwise CPU.
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')
