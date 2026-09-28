import pandas as pd
from server.src.utils.pandas_util import dataframe_to_flat_comma_text


def test_dataframe_to_flat_comma_text_formats_header_and_rows() -> None:
    df = pd.DataFrame({'name': ['a', 'b'], 'value': [1, 2]})

    text = dataframe_to_flat_comma_text(df)

    assert text == 'name,value\na,1\nb,2'
