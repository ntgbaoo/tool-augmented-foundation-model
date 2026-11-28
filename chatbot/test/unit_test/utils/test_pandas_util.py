import pandas as pd

from chatbot.src.utils.pandas_util import dataframe_to_markdown_text


def test_dataframe_to_markdown_text_formats_table() -> None:
    df = pd.DataFrame({'name': ['a', 'b'], 'value': [1, 2]})

    text = dataframe_to_markdown_text(df)

    assert text == ('| name | value |\n| --- | --- |\n| a | 1 |\n| b | 2 |')


def test_dataframe_to_markdown_text_header_only_when_no_rows() -> None:
    df = pd.DataFrame({'name': [], 'value': []})

    text = dataframe_to_markdown_text(df)

    assert text == '| name | value |\n| --- | --- |'
