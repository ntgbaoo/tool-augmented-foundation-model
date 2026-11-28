from __future__ import annotations

import difflib
import inspect
from collections.abc import Callable
from functools import cached_property
from typing import Any, List

import networkx as nx

from chatbot.src.service.graph.networkx_supported_metrics import (
    list_supported_networkx_metric_names,
    resolve_supported_networkx_metric,
    strip_networkx_function_doc,
)
from chatbot.src.utils.error_util import log_seq_with_limit

_INJECTED_PARAM_NAMES: frozenset[str] = frozenset({'G', 'backend', 'backend_kwargs'})


class NetworkXAPIClient:
    r"""Resolve and run allowlisted public NetworkX metrics on a runtime graph.

    Supported function names are discovered via ``networkx_supported_metrics`` (public
    ``getattr(nx, name)`` with LLM-oriented filters). The graph argument is always
    bound in code; callers pass only ``func_name`` and optional ``kwargs``.
    """

    @cached_property
    def support_networkX_functions(self) -> List[str]:
        r"""List public NetworkX function names allowed for tool execution.

        Returns:
            List[str]: Sorted, deduplicated allowlisted metric names that pass
                module, signature, and return-type filters in
                ``networkx_supported_metrics``.
        """
        return sorted(set(list_supported_networkx_metric_names()))

    def find_similar_support_functions(
        self, func_name: str, top_k: int = 2
    ) -> List[str]:
        r"""Suggest allowlisted NetworkX function names similar to ``func_name``.

        Uses ``difflib.get_close_matches`` against ``support_networkX_functions`` so
        tool errors can recommend likely typos when the exact name is not allowlisted.

        Args:
            func_name (str): NetworkX API name the caller attempted (e.g. from the LLM).
            top_k (int): Maximum number of suggestions to return.

        Returns:
            List[str]: Up to top_k closely matching function names with a similarity
                score of 0.6 or above. Returns an empty list if no close matches
                are found.

        Notes:
            Similarity cutoff is set to 0.6 (difflib default), which balances
            catching common typos without introducing noisy suggestions:
            - 0.8+ strict, only near-exact matches.
            - 0.6  default, catches most common typos.
            - 0.4- loose, may return irrelevant suggestions.
        """
        return difflib.get_close_matches(
            func_name, self.support_networkX_functions, n=top_k, cutoff=0.6
        )

    def get_networkX_function_code_doc(self, func_name: str) -> str:
        r"""Build LLM-oriented documentation for one supported NetworkX function.

        Omits injected parameters ``G``, ``backend``, and ``backend_kwargs`` from
        the displayed signature and strips numpydoc ``Examples`` from the docstring.

        Args:
            func_name (str): Public NetworkX API name (e.g. ``pagerank``).

        Returns:
            str: Function name, caller-facing parameter signature, and documentation.

        Raises:
            ValueError: If ``func_name`` is not in ``support_networkX_functions``.
        """
        if func_name not in self.support_networkX_functions:
            raise ValueError(
                f'{func_name} is not supported. Please select from '
                f'{log_seq_with_limit(self.support_networkX_functions)}'
            )

        func = resolve_supported_networkx_metric(func_name)
        if func is None:
            raise ValueError(
                f'{func_name} is not supported. Please select from '
                f'{log_seq_with_limit(self.support_networkX_functions)}'
            )

        return self._get_networkX_func_doc(func)

    def execute_networkX_function(
        self, graph: nx.DiGraph, func_name: str, kwargs: dict
    ) -> Any:
        r"""Invoke a supported NetworkX function on ``graph``.

        Args:
            graph (nx.DiGraph): Runtime graph (e.g. from ``GraphModality.networkx_graph``).
            func_name (str): Public NetworkX API name.
            kwargs (dict): Keyword arguments for the function; must not include ``G``.

        Returns:
            Any: Raw return value from NetworkX (serialize before sending to the LLM).

        Raises:
            ValueError: If ``func_name`` is not allowlisted.
        """
        fn = resolve_supported_networkx_metric(func_name)
        if fn is None:
            raise ValueError(f'{func_name} is not supported')
        return fn(graph, **kwargs)

    def _get_networkX_func_doc(self, func: Callable[..., object]) -> str:
        signature = inspect.signature(func)
        kept = [
            p
            for p in signature.parameters.values()
            if p.name not in _INJECTED_PARAM_NAMES
        ]
        return f"""
Function name: {func.__name__}

Input parameters: {str(signature.replace(parameters=kept))}

Documentation:
{strip_networkx_function_doc(inspect.getdoc(func) or '')}
        """
