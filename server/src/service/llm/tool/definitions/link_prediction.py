import logging
import sys
from pathlib import Path
from typing import Any, List, Type

import torch
from huggingface_hub import snapshot_download
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import BaseModel, Field, PrivateAttr
from safetensors.torch import load_file
from server.src.dto.runtime.graph_modality import GraphModality
from server.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)
from server.src.utils.torch_util import get_device
from torch_geometric.data import Data  # type: ignore[import-untyped]

DEFAULT_ULTRA_MODEL_ID = 'mgalkin/ultra_3g'


class KnowledgeGraphLinkPredictionULTRAInput(RuntimeAwareToolInput):
    r"""Input for ULTRA zero-shot tail prediction on a runtime graph.

    Query shape: (request_src_label, request_relation_label, ?).
    """

    graph_id: str = Field(
        min_length=1,
        description=(
            'Runtime graph id from <available_graphs> (e.g. graph_0). Build the graph '
            'from CSV first if none is listed.'
        ),
    )
    request_src_label: str = Field(
        min_length=1,
        description=(
            'Exact source node label for the query head. Must match a normalized label '
            'from the graph (spaces become underscores).'
        ),
    )
    request_relation_label: str = Field(
        min_length=1,
        description=(
            'Exact relation label for the query (head, relation, ?). Must appear in '
            'the graph relation list from build_graph or <available_graphs>.'
        ),
    )
    top_k: int = Field(
        default=5,
        ge=1,
        description='Number of highest-scoring tail node predictions to return.',
    )


class PredictedTuple(BaseModel):
    r"""One ranked tail candidate for a link prediction query."""

    src: str = Field(description='Source node label from the query.')
    relation: str = Field(description='Relation label from the query.')
    dst: str = Field(description='Predicted destination node label.')
    confidence_score: float = Field(
        description='ULTRA confidence score for this (src, relation, dst) candidate.',
    )


class KnowledgeGraphLinkPredictionULTRAOutput(BaseModel):
    r"""Ranked tail predictions for (head, relation, ?)."""

    predicted_tuples: List[PredictedTuple] = Field(
        description='Top tail candidates ordered by descending score.',
    )


class KnowledgeGraphLinkPredictionULTRATool(BaseToolDefinition):
    r"""Zero-shot knowledge-graph link prediction with ULTRA (mgalkin/ultra_3g).

    Scores all candidate tail nodes for a fixed (source, relation) query on a graph
    already stored in the runtime graph repository.
    """

    name: str = 'knowledge_graph_link_prediction'
    description: str = """
        Predict likely destination nodes for a knowledge-graph query (source, relation, ?)
        using ULTRA zero-shot link prediction. Requires a graph built in this session
        (build_graph_from_csv) and listed in <available_graphs>. Pass graph_id and exact
        normalized node/relation labels from the build output or graph label lists.
        Returns top_k ranked (src, relation, dst) candidates with scores. Use when the
        user asks who/what a entity is linked to, missing links, or likely neighbors
        for a given relation — not for general NetworkX metrics or path finding.

        Do NOT use without a runtime graph id. Do NOT guess labels; use labels from
        the graph artifact. Do NOT use for non-graph or CSV-only questions without
        building a graph first.
    """
    args_schema: Type[BaseModel] = KnowledgeGraphLinkPredictionULTRAInput
    pretrain_models_path: Path = Field(
        description='The path to the pretrain models directory.',
    )

    _ultra_dir: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)
    _device: torch.device | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self.pretrain_models_path.mkdir(parents=True, exist_ok=True)
        model_dir = (
            self.pretrain_models_path
            / self.name
            / DEFAULT_ULTRA_MODEL_ID.replace('/', '--')
        )
        self._ultra_dir = model_dir
        if not (model_dir / 'config.json').exists():
            snapshot_download(
                repo_id=DEFAULT_ULTRA_MODEL_ID,
                local_dir=str(model_dir),
            )
        ultra_dir_str = str(model_dir)
        if ultra_dir_str not in sys.path:
            sys.path.insert(0, ultra_dir_str)
        patch_ultra_layers_for_modern_pyg()
        from modeling import (  # type: ignore[import-not-found]
            UltraConfig,
            UltraForKnowledgeGraphReasoning,
        )

        config = UltraConfig.from_json_file(model_dir / 'config.json')
        model = UltraForKnowledgeGraphReasoning(config)
        device = get_device()
        state = load_file(model_dir / 'model.safetensors', device=str(device))
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        self._model = model
        self._device = device

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        input = KnowledgeGraphLinkPredictionULTRAInput.model_validate(kwargs)

        graph_repository = runtime.context.graph_repository
        graph_modality = graph_repository.get(input.graph_id)

        if graph_modality is None:
            logging.warning(
                '%s: graph id %s not found in repository.',
                self.__class__.__name__,
                input.graph_id,
            )
            raise ToolException(
                f'Provided graph id {input.graph_id} does not exist. '
                f'Please call the tool again and select graph id from this list: '
                f'{graph_repository.ids()}'
            )

        try:
            src_node_id = graph_modality.get_node_id(input.request_src_label)
        except KeyError:
            raise ToolException(
                f'Request src node label {input.request_src_label} does not exist in '
                f'graph {input.graph_id}. Please select node label from '
                f'{graph_modality.node_labels_list}'
            )

        try:
            relation_id = graph_modality.get_relation_id(input.request_relation_label)
        except KeyError:
            raise ToolException(
                f'Request relation label {input.request_relation_label} does not exist '
                f'in graph {input.graph_id}. Please select relation label from '
                f'{graph_modality.relation_labels_list}'
            )

        device = get_device()
        if self._device != device:
            self._model.to(device)
            self._device = device

        data = self._prepare_ultra_data(graph_modality)
        scores = self._predict_tail_scores(
            data,
            src_node_id,
            relation_id,
            device,
        )
        scores = scores.clone()
        scores[src_node_id] = float('-inf')

        probs = torch.softmax(scores, dim=0)

        topk = probs.topk(min(input.top_k, probs.numel()))
        predicted_tuples: list[PredictedTuple] = []
        for score, tail_id in zip(
            topk.values.tolist(), topk.indices.tolist(), strict=True
        ):
            label = graph_modality.node_idx_map[tail_id]
            predicted_tuples.append(
                PredictedTuple(
                    src=input.request_src_label,
                    relation=input.request_relation_label,
                    dst=label,
                    confidence_score=score,
                )
            )

        output = KnowledgeGraphLinkPredictionULTRAOutput(
            predicted_tuples=predicted_tuples,
        )

        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=output.model_dump_json(),
                        tool_call_id=runtime.tool_call_id,
                        artifact=output,
                    )
                ],
            },
        )

    def _prepare_ultra_data(self, graph: GraphModality) -> Data:
        from ultra.tasks import build_relation_graph  # type: ignore[import-not-found]

        num_nodes = len(graph.node_idx_map)
        num_rels = len(graph.relation_idx_map)

        edge_index = torch.cat(
            [graph.edge_index_tensor, graph.edge_index_tensor.flip(0)],
            dim=1,
        )
        edge_type = torch.cat(
            [graph.edge_type_tensor, graph.edge_type_tensor + num_rels],
        )

        data = Data(
            edge_index=edge_index,
            edge_type=edge_type,
            num_nodes=num_nodes,
            num_relations=num_rels * 2,
        )

        return build_relation_graph(data)

    @torch.no_grad()
    def _predict_tail_scores(
        self,
        data: Data,
        head_id: int,
        relation_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        r"""Score all candidate tails for query (head, relation, ?). Shape: (num_nodes,)."""
        from ultra import tasks  # type: ignore[import-not-found]

        data = data.to(device)
        self._model.eval()

        batch = torch.tensor([[head_id, 0, relation_id]], device=device)
        t_batch, _h_batch = tasks.all_negative(data, batch)
        scores = self._model(data, t_batch)
        return scores[0]


def patch_ultra_layers_for_modern_pyg() -> None:
    r"""ULTRA's custom ``propagate`` uses ``Inspector.distribute`` (removed in PyG 2.6+).

    Route to standard ``MessagePassing.propagate`` (message + aggregate); slower than
    fused rspmm but works on current torch-geometric.
    """
    from torch_geometric.nn.conv import MessagePassing  # type: ignore[import-untyped]
    from ultra.layers import GeneralizedRelationalConv  # type: ignore[import-not-found]

    def propagate(self, edge_index, size=None, **kwargs):
        return MessagePassing.propagate(self, edge_index, size, **kwargs)

    GeneralizedRelationalConv.propagate = propagate  # type: ignore[method-assign]
