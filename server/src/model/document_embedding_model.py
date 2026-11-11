from datetime import datetime
from typing import List

from pydantic import BaseModel, Field


class VectorStoreEntryModel(BaseModel):
    r"""Persisted vector-store row with text and embedding.

    Attributes:
        document_embedding_id: Primary key assigned by the database.
        document: Indexed text content.
        embedding: Dense vector stored in pgvector.
        created_at: Row creation timestamp from the database.
    """

    document_embedding_id: str = Field(
        ...,
        description='Primary key (UUID) assigned when the row is persisted.',
    )

    document: str = Field(
        ...,
        description='Full text content indexed for similarity search.',
    )

    embedding: List[float] = Field(
        ...,
        description='Dense embedding vector; dimension must match the pgvector column.',
    )

    created_at: datetime = Field(
        ...,
        description='Timestamp when the row was created in the database.',
    )


class NetworkXFunctionDocModel(VectorStoreEntryModel):
    r"""NetworkX function documentation stored in the vector index.

    Attributes:
        function_name: Allowlisted public NetworkX API name (unique per row).
    """

    function_name: str = Field(
        ...,
        description=(
            'Allowlisted public NetworkX API name (unique upsert key), e.g. pagerank.'
        ),
    )


class EmbeddedDocument(BaseModel):
    r"""Payload for indexing text and its embedding before persistence.

    Attributes:
        document: Text to store and embed.
        embedding: Vector with the same dimension as the target pgvector column.
    """

    document: str = Field(
        ...,
        description='Text to store and embed before upsert into the vector store.',
    )

    embedding: List[float] = Field(
        ...,
        description='Precomputed embedding for document; length must match store schema.',
    )


class NetworkXFunctionDocEmbeddedDocument(EmbeddedDocument):
    r"""Write payload for one NetworkX function doc in the vector store.

    Attributes:
        function_name: Allowlisted NetworkX API name used as the upsert key.
    """

    function_name: str = Field(
        ...,
        description=(
            'Allowlisted NetworkX function name used as the upsert key in the index.'
        ),
    )
