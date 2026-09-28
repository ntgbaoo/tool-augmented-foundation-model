import logging
from typing import Any, Type

from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field
from server.src.dto.request.media import Media, MediaKind
from server.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)
from server.src.utils.pandas_util import PandasDataFrameText


class PreviewCSVMediaInput(RuntimeAwareToolInput):
    r"""Input schema for paginated CSV preview.

    Args:
        media_id (str): Runtime media ID of the CSV artifact to preview.
        page (int): One-based page index; each page contains up to ``page_rows_cap``
            rows from the tool instance.
    """

    media_id: str = Field(
        description=(
            'The id of the CSV within global context to preview. Must be a CSV '
            'artifact from <available_media>.'
        ),
        min_length=1,
    )
    page: int = Field(
        default=1,
        ge=1,
        description=(
            'One-based page number. Use page 2, 3, … when the prior tool result '
            'has has_next_page true.'
        ),
    )


class PreviewCSVMediaOutput(BaseModel):
    r"""Structured tool output for one page of CSV content.

    The ``csv`` field holds a DataFrame in memory; JSON serialization emits
    comma-separated column and row text via ``PandasDataFrameText``.

    Args:
        csv (PandasDataFrameText): Rows for the requested page (may be empty).
        has_next_page (bool): True if a later page exists.
        has_previous_page (bool): True if page is greater than 1.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    csv: PandasDataFrameText = Field(
        description=(
            'Paginated slice of the CSV as a DataFrame; serializes to comma-separated '
            'text (header line plus one line per row) in tool JSON output.'
        ),
    )
    has_next_page: bool = Field(
        description='True when more rows exist after this page; request the next page.',
    )
    has_previous_page: bool = Field(
        description='True when page > 1; request a lower page number to go back.',
    )


class PreviewCSVMediaTool(BaseToolDefinition):
    r"""Preview CSV media from the runtime repository with pagination.

    Loads the CSV via ``CsvMedia.materialize()``, returns one page of rows plus
    navigation flags so the orchestrator can scan large files without loading all
    rows into context at once.

    Args:
        page_rows_cap (int): Maximum number of data rows returned per page.
    """

    name: str = 'preview_csv_media'
    description: str = """
        Inspect a CSV uploaded with the prompt: column names and a paginated slice
        of rows. Pass media_id from <available_media> and page (default 1). Use
        when the user asks what is in a CSV, which columns exist, or to read data
        before build_graph_from_csv. If has_next_page is true in the result, call
        again with page incremented. Do NOT use for images or audio.
    """
    args_schema: Type[BaseModel] = PreviewCSVMediaInput

    page_rows_cap: int = Field(
        default=50,
        ge=1,
        description='Maximum data rows included in each page of the preview.',
    )

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Load a CSV artifact and return one paginated preview page.

        Args:
            runtime (ToolExecutionRuntime): Injected LangGraph tool runtime.
            **kwargs: Validated as ``PreviewCSVMediaInput``.

        Returns:
            Command: State update with a ``ToolMessage`` whose content is JSON
            from ``PreviewCSVMediaOutput.model_dump_json()``.

        Raises:
            ToolException: If ``media_id`` is missing, not CSV, or not in the
                repository.
        """
        logging.info(f'{self.__class__.__name__} executing with input: {kwargs}')
        input = PreviewCSVMediaInput.model_validate(kwargs)

        media_repository = runtime.context.media_repository
        media: Media | None = media_repository.get_media_artifact(input.media_id)

        if media is None:
            logging.warning(
                f'{self.__class__.__name__} Caller provided csv id {input.media_id} '
                'but it was not found in media repository.'
            )
            raise ToolException(
                f'CSV with id {input.media_id} not found in media repository.'
                f'Please select an CSV id from this list: {media_repository.get_media_ids_by_kind(MediaKind.CSV)}'
            )

        if media.kind != MediaKind.CSV:
            logging.warning(
                f'{self.__class__.__name__} Caller provided CSV id {input.media_id} '
                'but it is not a CSV.'
            )
            raise ToolException(
                f'Media with id {input.media_id} is not a CSV.'
                f'Please select a CSV from this list: {media_repository.get_media_ids_by_kind(MediaKind.CSV)}'
            )

        df = media.materialize()

        output = PreviewCSVMediaOutput(
            csv=df.iloc[0:0], has_next_page=False, has_previous_page=False
        )

        offset = (input.page - 1) * self.page_rows_cap
        cutoff = offset + self.page_rows_cap

        output.has_next_page = cutoff < len(df)
        output.has_previous_page = offset > 0

        if offset >= len(df):
            return Command(
                update={
                    'messages': [
                        ToolMessage(
                            content=output.model_dump_json(),
                            tool_call_id=runtime.tool_call_id,
                            artifact=output,
                        )
                    ],
                }
            )

        page_df = df.iloc[offset : min(cutoff, len(df))]

        output.csv = page_df

        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=output.model_dump_json(),
                        tool_call_id=runtime.tool_call_id,
                        artifact=output,
                    )
                ],
            }
        )
