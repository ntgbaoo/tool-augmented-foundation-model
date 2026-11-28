from typing import Annotated

import pandas as pd
from pydantic import PlainSerializer


def _markdown_cell(value: object) -> str:
    text = str(value).replace('|', '\\|').replace('\n', ' ').strip()
    return text if text else ' '


def dataframe_to_markdown_text(df: pd.DataFrame) -> str:
    r"""Format a DataFrame as a Markdown pipe table for LLM tool output.

    Args:
        df (pd.DataFrame): Table to serialize (typically one paginated page).

    Returns:
        str: GitHub-flavored Markdown table (header, separator, rows). Column
        headers only when there are zero rows.
    """
    if len(df.columns) == 0:
        return '_Empty table (no columns)._'

    headers = [_markdown_cell(col) for col in df.columns]
    header_row = '| ' + ' | '.join(headers) + ' |'
    separator_row = '| ' + ' | '.join('---' for _ in headers) + ' |'

    if len(df) == 0:
        return '\n'.join([header_row, separator_row])

    body_rows = [
        '| ' + ' | '.join(_markdown_cell(v) for v in row) + ' |'
        for row in df.itertuples(index=False, name=None)
    ]
    return '\n'.join([header_row, separator_row, *body_rows])


# Kept for imports/tests that still reference the old name.
dataframe_to_flat_comma_text = dataframe_to_markdown_text

PandasDataFrameText = Annotated[
    pd.DataFrame,
    PlainSerializer(dataframe_to_markdown_text, return_type=str),
]
