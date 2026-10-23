from typing import Sequence


def log_seq_with_limit(seq: Sequence[str], limit: int = 10) -> str:
    r"""Format a sequence as a bracketed string for error messages.

    Args:
        seq (Sequence[str]): Values to include (typically function or id names).
        limit (int): Maximum number of elements to show before truncating.

    Returns:
        str: Bracketed, comma-separated preview; appends ``N+...`` when truncated.
    """
    if len(seq) <= limit:
        return '[' + ','.join(seq) + ']'
    overflow = len(seq) - limit
    return '[' + ','.join(seq[:limit]) + f'{overflow}+...]'
