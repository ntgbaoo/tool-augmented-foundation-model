import logging
from typing import Any, Type

import pandas as pd
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import BaseModel, Field

from chatbot.src.dto.request.media import Media, MediaKind
from chatbot.src.dto.runtime.graph_modality import GraphModality
from chatbot.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)


class BuildGraphFromCSVInput(RuntimeAwareToolInput):
    r"""Input schema for building a graph from CSV columns.

    Args:
        media_id (str): Runtime CSV media id from ``<available_media>``.
        source_node_column_name (str): CSV column for edge source nodes.
        destination_node_column_name (str): CSV column for edge destination nodes.
        relation_column_name (str): CSV column for edge relation or type labels.
    """

    media_id: str = Field(
        min_length=1,
        description=(
            'Runtime media id of the CSV artifact; must appear in <available_media> '
            'and refer to MediaKind.CSV.'
        ),
    )

    source_node_column_name: str = Field(
        min_length=1,
        description='Exact CSV header name for the source node of each edge.',
    )

    destination_node_column_name: str = Field(
        min_length=1,
        description='Exact CSV header name for the destination node of each edge.',
    )

    relation_column_name: str = Field(
        min_length=1,
        description='Exact CSV header name for the relation or edge type label.',
    )


class BuildGraphFromCSVOutput(BaseModel):
    r"""Structured tool output after a graph is stored in the runtime repository.

    Args:
        new_graph_id (str): Id assigned by ``RuntimeGraphRepository.add``.
    """

    new_graph_id: str = Field(
        description=(
            'Runtime graph id (e.g. graph_0) to use in <available_graphs> and '
            'downstream graph analysis tools.'
        ),
    )


class BuildGraphFromCSVTool(BaseToolDefinition):
    r"""Build a directed knowledge graph from CSV edge columns.

    Reads the CSV via ``CsvMedia.materialize()``, validates column names, converts
    rows to a ``GraphModality``, and registers it in ``ToolRuntimeContext.graph_repository``.
    The new graph id is appended to agent state for later tool calls.

    """

    name: str = 'build_graph_from_csv'
    description: str = """
        Construct a runtime graph from a CSV edge list. Pass media_id from
        <available_media> and the exact column names for source nodes, destination
        nodes, and relations (preview_csv_media helps discover columns). Returns
        new_graph_id for use in <available_graphs> and graph expert tools. Use after
        confirming column names; do NOT use for non-CSV media.
    """
    args_schema: Type[BaseModel] = BuildGraphFromCSVInput

    def _validate_provided_columns(
        self, input: BuildGraphFromCSVInput, df: pd.DataFrame
    ) -> None:
        r"""Ensure all configured column names exist on the materialized DataFrame.

        Args:
            input (BuildGraphFromCSVInput): Tool input with column name fields.
            df (pd.DataFrame): Parsed CSV from ``media.materialize()``.

        Raises:
            ToolException: If any configured column name is missing from ``df``.
        """
        columns = df.columns.tolist()

        invalid_column_names = []
        for provided_column_name in [
            input.source_node_column_name,
            input.destination_node_column_name,
            input.relation_column_name,
        ]:
            if provided_column_name not in columns:
                invalid_column_names.append(provided_column_name)

        has_invalid_column_names = len(invalid_column_names) > 0
        if has_invalid_column_names:
            raise ToolException(
                f'Provided column names :{",".join(invalid_column_names)} can not be found in the CSV: {input.media_id}.'
                f'Please select from existing column names in {input.media_id} CSV: {",".join(columns)}'
            )

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Materialize CSV rows into a graph and register it in the runtime repository.

        Args:
            runtime (ToolExecutionRuntime): Injected LangGraph tool runtime.
            **kwargs: Validated as ``BuildGraphFromCSVInput``.

        Returns:
            Command: Updates ``graph_ids`` and adds a ``ToolMessage`` with the new id.

        Raises:
            ToolException: If ``media_id`` is missing, not CSV, columns are invalid,
                or the artifact is not in the media repository.
        """
        input = BuildGraphFromCSVInput.model_validate(kwargs)

        media_repository = runtime.context.media_repository
        graph_repository = runtime.context.graph_repository
        media: Media | None = media_repository.get(input.media_id)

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

        df: pd.DataFrame = media.materialize()
        self._validate_provided_columns(input, df)

        try:
            graph_modality = GraphModality.from_raw(
                src=df[input.source_node_column_name].astype(str).tolist(),
                dst=df[input.destination_node_column_name].astype(str).tolist(),
                relation=df[input.relation_column_name].astype(str).tolist(),
            )
        except ValueError as e:
            logging.info(
                f"'{self.__class__.__name__}: fail to construct a graph due to : {e}"
            )
            raise ToolException(
                f"Can't build graph from provide CSV due to bad inputs: {e}"
            )
        except Exception as e:
            logging.error(
                f"'{self.__class__.__name__}: Unexpected error while constructing graph - {e}"
            )
            raise ToolException('Unexpected error while trying constructing the graph')

        new_graph_id = graph_repository.add(graph_modality)

        response = (
            f'Built graph and added to graph runtime repository with id:{new_graph_id}.'
            f'Graph structure: {str(graph_modality)}'
        )

        return Command(
            update={
                'graph_ids': [new_graph_id],
                'messages': [
                    ToolMessage(
                        content=response,
                        tool_call_id=runtime.tool_call_id,
                        artifact=BuildGraphFromCSVOutput(
                            new_graph_id=new_graph_id,
                        ),
                    )
                ],
            },
        )
