import torch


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
