import pytest

from model_service.src.exception.base import AppError, ErrorCode
from model_service.src.exception.model import ModelNotSupportException


def test_app_error_uses_default_user_message() -> None:
    error = ModelNotSupportException(internal_error_message='model missing')

    assert error.internal_error_message == 'model missing'
    assert (
        error.user_error_message == ModelNotSupportException.default_user_error_message
    )
    assert error.error_code == ErrorCode.MODEL_NOT_SUPPORT


def test_app_error_subclass_must_declare_required_attributes() -> None:
    with pytest.raises(TypeError, match='must define class attributes'):

        class Broken(AppError):
            pass
