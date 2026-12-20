from unittest.mock import patch

import torch

from model_service.src.utils.torch_util import get_device


def test_get_device_returns_cuda_when_available() -> None:
    with (
        patch(
            'model_service.src.utils.torch_util.torch.cuda.is_available',
            return_value=True,
        ),
        patch(
            'model_service.src.utils.torch_util.torch.backends.mps.is_available',
            return_value=False,
        ),
    ):
        assert get_device() == torch.device('cuda')


def test_get_device_returns_mps_when_cuda_unavailable() -> None:
    with (
        patch(
            'model_service.src.utils.torch_util.torch.cuda.is_available',
            return_value=False,
        ),
        patch(
            'model_service.src.utils.torch_util.torch.backends.mps.is_available',
            return_value=True,
        ),
    ):
        assert get_device() == torch.device('mps')


def test_get_device_returns_cpu_as_fallback() -> None:
    with (
        patch(
            'model_service.src.utils.torch_util.torch.cuda.is_available',
            return_value=False,
        ),
        patch(
            'model_service.src.utils.torch_util.torch.backends.mps.is_available',
            return_value=False,
        ),
    ):
        assert get_device() == torch.device('cpu')
