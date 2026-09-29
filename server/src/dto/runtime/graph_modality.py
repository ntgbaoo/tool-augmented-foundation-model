from functools import cached_property
from typing import Any, Dict, List

import networkx as nx
from pydantic import BaseModel, Field, model_validator


class GraphModality(BaseModel):
    r"""Runtime knowledge-graph artifact as parallel edge lists and index maps.

    Edge rows share the same length: ``src_idx[i]``, ``dst_idx[i]``, and
    ``relation_idx[i]`` describe one directed edge. ``node_idx_map`` and
    ``relation_idx_map`` map integer indices to normalized string labels used when
    building a NetworkX graph.

    Attributes:
        src_idx (List[int]): Source node index per edge.
        dst_idx (List[int]): Destination node index per edge.
        relation_idx (List[int]): Relation type index per edge.
        node_idx_map (Dict[int, str]): Node index to display label.
        relation_idx_map (Dict[int, str]): Relation index to display label.
    """

    src_idx: List[int] = Field(
        min_length=1,
        description='Source node index for each edge, aligned with dst_idx and relation_idx.',
    )
    dst_idx: List[int] = Field(
        min_length=1,
        description='Destination node index for each edge, aligned with src_idx and relation_idx.',
    )
    relation_idx: List[int] = Field(
        min_length=1,
        description='Relation type index for each edge, aligned with src_idx and dst_idx.',
    )

    node_idx_map: Dict[int, str] = Field(
        default_factory=dict,
        description='Maps each node index to its normalized string label (CSV cell value).',
    )

    relation_idx_map: Dict[int, str] = Field(
        default_factory=dict,
        description='Maps each relation index to its normalized string label (CSV cell value).',
    )

    @model_validator(mode='after')
    def validate_inputs_length(self) -> 'GraphModality':
        if not (len(self.src_idx) == len(self.dst_idx) == len(self.relation_idx)):
            raise ValueError('Lengths of src, dst and relation must be equal')
        return self

    @model_validator(mode='after')
    def validate_mapping(self) -> 'GraphModality':
        unique_src = set(self.src_idx)
        unique_dst = set(self.dst_idx)
        unique_r = set(self.relation_idx)
        all_nodes_in_map = set(self.node_idx_map.keys())
        all_relations_in_map = set(self.relation_idx_map.keys())

        missing_nodes = (unique_src | unique_dst) ^ all_nodes_in_map
        missing_relations = unique_r ^ all_relations_in_map

        if missing_nodes:
            raise ValueError('Nodes in src and dst do not align with nodes in mapping')

        if missing_relations:
            raise ValueError('Relations index do not align with relations in mapping')
        return self

    @cached_property
    def networkx_graph(self) -> nx.DiGraph:
        r"""Directed NetworkX graph with labeled nodes and relation edge attributes.

        Built lazily on first access and cached on this instance. Node and relation
        labels come from ``node_idx_map`` and ``relation_idx_map``.

        Returns:
            nx.DiGraph: Graph whose edges carry a ``relation`` attribute per edge.
        """
        g: nx.DiGraph = nx.DiGraph()
        for u, v, r in zip(self.src_idx, self.dst_idx, self.relation_idx, strict=True):
            g.add_edge(
                self.node_idx_map[u],
                self.node_idx_map[v],
                relation=self.relation_idx_map[r],
            )
        return g

    @classmethod
    def _normalize_str_list(cls, items: List[str]) -> List[str]:
        return [item.strip().replace(' ', '_') for item in items]

    @staticmethod
    def _inverse_map(mapping: Dict[Any, Any]) -> Dict[Any, Any]:
        return {value: key for key, value in mapping.items()}

    @classmethod
    def from_raw(
        cls,
        src: List[str],
        dst: List[str],
        relation: List[str],
    ) -> 'GraphModality':
        r"""Build a graph modality from parallel string columns (e.g. CSV cells).

        Normalizes labels (strip, spaces to underscores), assigns stable integer
        indices in first-seen order, and validates list lengths before construction.

        Args:
            src (List[str]): Source node label per row.
            dst (List[str]): Destination node label per row.
            relation (List[str]): Relation label per row.

        Returns:
            GraphModality: Validated edge-list representation ready for the runtime
            graph repository.

        Raises:
            ValueError: If ``src``, ``dst``, and ``relation`` differ in length or
                fail Pydantic validation after indexing.
        """
        if not (len(src) == len(dst) == len(relation)):
            raise ValueError('Lengths of src, dst and relation must be equal')

        normalized_src = cls._normalize_str_list(src)
        normalized_dst = cls._normalize_str_list(dst)
        normalized_relation = cls._normalize_str_list(relation)

        src_idx: List[int] = []
        dst_idx: List[int] = []
        relation_idx: List[int] = []
        label_to_node_idx: Dict[str, int] = {}
        label_to_relation_idx: Dict[str, int] = {}

        for node in normalized_src:
            src_idx.append(label_to_node_idx.setdefault(node, len(label_to_node_idx)))

        for node in normalized_dst:
            dst_idx.append(label_to_node_idx.setdefault(node, len(label_to_node_idx)))

        for rel in normalized_relation:
            relation_idx.append(
                label_to_relation_idx.setdefault(rel, len(label_to_relation_idx))
            )

        return cls(
            src_idx=src_idx,
            dst_idx=dst_idx,
            relation_idx=relation_idx,
            node_idx_map=cls._inverse_map(label_to_node_idx),
            relation_idx_map=cls._inverse_map(label_to_relation_idx),
        )
