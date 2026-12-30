"""Registry of Lambda definitions marked for deployment."""

from typing import TypeVar

from model_service.src.service.aws_lambda.base import LambdaDefinition

TLambda = TypeVar('TLambda', bound=LambdaDefinition)


class LambdaRegistry:
    """Stores Lambda definition classes that should be deployed."""

    def __init__(self) -> None:
        self._definitions: dict[str, type[LambdaDefinition]] = {}

    def register(self, definition_cls: type[TLambda]) -> None:
        """Register one Lambda definition under its function name."""
        function_name = definition_cls.function_name()
        if not function_name:
            raise ValueError(f'{definition_cls.__name__} must return a function name')
        if function_name in self._definitions:
            raise ValueError(f'Lambda already registered: {function_name}')
        self._definitions[function_name] = definition_cls

    def get_registered(self) -> list[type[LambdaDefinition]]:
        """Return every registered Lambda definition."""
        _ensure_definitions_loaded()
        return list(self._definitions.values())


DEFAULT_LAMBDA_REGISTRY = LambdaRegistry()


def register_lambda(definition_cls: type[TLambda]) -> type[TLambda]:
    """Register ``definition_cls`` on the default Lambda registry."""
    DEFAULT_LAMBDA_REGISTRY.register(definition_cls)
    return definition_cls


def _ensure_definitions_loaded() -> None:
    """Import definition modules so ``@register_lambda`` runs."""
    import model_service.src.service.aws_lambda.definitions  # noqa: F401
