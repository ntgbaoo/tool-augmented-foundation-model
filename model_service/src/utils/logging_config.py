import logging

from model_service.src.global_config import DEFAULT_LOG_LEVEL, VALID_LOG_LEVELS

UVICORN_LOGGER_NAMES = ('uvicorn', 'uvicorn.error', 'uvicorn.access')


def configure_logging(level: str | None = None) -> None:
    log_level_name = (level or DEFAULT_LOG_LEVEL).upper()
    if log_level_name not in VALID_LOG_LEVELS:
        logging.warning(
            'Invalid log level %r; falling back to %s',
            log_level_name,
            DEFAULT_LOG_LEVEL,
        )
        log_level_name = DEFAULT_LOG_LEVEL

    log_level = getattr(logging, log_level_name)

    logging.basicConfig(
        level=log_level,
        format='%(levelname)s:\t%(message)s',
        force=True,
    )

    for logger_name in UVICORN_LOGGER_NAMES:
        logger = logging.getLogger(logger_name)
        # uvicorn.error is where unhandled request tracebacks are written.
        if logger_name == 'uvicorn.error':
            logger.setLevel(log_level)
        else:
            logger.setLevel(logging.CRITICAL)
