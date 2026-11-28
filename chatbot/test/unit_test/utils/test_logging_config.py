import logging

from chatbot.src.global_config import DEFAULT_LOG_LEVEL
from chatbot.src.utils.logging_config import configure_logging


def test_configure_logging_falls_back_for_invalid_level() -> None:
    configure_logging('NOT_A_LEVEL')

    assert logging.getLogger().level == getattr(logging, DEFAULT_LOG_LEVEL)
