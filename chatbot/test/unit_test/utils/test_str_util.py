import pytest

from chatbot.src.utils.str_util import is_valid_uuid


@pytest.mark.parametrize(
    'value',
    [
        '284ff818-2933-407c-9f8c-05d57a02372d',
        '6ba7b810-9dad-11d1-80b4-00c04fd430c8',
    ],
)
def test_is_valid_uuid_returns_true_for_valid_values(value: str) -> None:
    assert is_valid_uuid(value) is True


@pytest.mark.parametrize(
    'value',
    [
        '',
        'not-a-uuid',
        '284ff818-2933-407c-9f8c',
        None,
        123,
    ],
)
def test_is_valid_uuid_returns_false_for_invalid_values(value) -> None:
    assert is_valid_uuid(value) is False
