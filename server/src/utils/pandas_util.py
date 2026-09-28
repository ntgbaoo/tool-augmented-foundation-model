from typing import Annotated

import pandas as pd
from pydantic import PlainSerializer


def dataframe_to_flat_comma_text(df: pd.DataFrame) -> str:
    r"""Format a DataFrame as comma-separated text for LLM tool output.

    The first line lists column names; each following line is one row with cell
    values joined by commas. Values are stringified; embedded commas are not quoted.

    Args:
        df (pd.DataFrame): Table to serialize (typically one paginated page).

    Returns:
        str: Multi-line comma-separated representation of ``df``.
    """
    cols = ','.join(str(c) for c in df.columns)
    lines = [cols]
    for row in df.itertuples(index=False, name=None):
        lines.append(','.join(str(v) for v in row))
    return '\n'.join(lines)


PandasDataFrameText = Annotated[
    pd.DataFrame,
    PlainSerializer(dataframe_to_flat_comma_text, return_type=str),
]
