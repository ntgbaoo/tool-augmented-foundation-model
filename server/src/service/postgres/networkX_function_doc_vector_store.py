from server.src.model.document_embedding_model import (
    NetworkXFunctionDocEmbeddedDocument,
    NetworkXFunctionDocModel,
)
from server.src.repository.vector_store_repository import VectorStoreRepositoryBase
from server.src.service.postgres.postgres_client import PostgresClient

TABLE = 'networkX_function_doc_vector_store'


class NetworkXFunctionDocVectorStorePostgres(
    VectorStoreRepositoryBase[
        NetworkXFunctionDocEmbeddedDocument,
        NetworkXFunctionDocModel,
    ],
):
    r"""Postgres pgvector store for allowlisted NetworkX function documentation.

    Upserts rows in ``networkX_function_doc_vector_store`` keyed by
    ``function_name``. Similarity search uses cosine distance (``<=>``).

    Args:
        postgres_client (PostgresClient): Client with pgvector types registered.
    """

    def __init__(self, postgres_client: PostgresClient):
        self._postgres_client = postgres_client

    def upsert(
        self, documents: list[NetworkXFunctionDocEmbeddedDocument]
    ) -> list[NetworkXFunctionDocModel]:
        r"""Insert or update NetworkX function docs by ``function_name``.

        Args:
            documents (list[NetworkXFunctionDocEmbeddedDocument]): Docs and
                embeddings to index.

        Returns:
            list[NetworkXFunctionDocModel]: Persisted rows after upsert.

        Raises:
            PostgresException: If the database returns no row for an insert.
        """
        sql = f"""
        INSERT INTO {TABLE} (function_name,function_document,embedding)
        VALUES (:function_name,:function_document,:embedding)
        ON CONFLICT (function_name) DO UPDATE SET
            function_document = EXCLUDED.function_document,
            embedding = EXCLUDED.embedding
        RETURNING
            document_embedding_id,
            function_name,
            function_document AS document,
            embedding,
            created_at
        """
        params_list = [
            {
                'function_name': embedding_model.function_name,
                'function_document': embedding_model.document,
                'embedding': embedding_model.embedding,
            }
            for embedding_model in documents
        ]

        results = self._postgres_client.executemany_and_fetch_all(sql, params_list)
        return [NetworkXFunctionDocModel.model_validate(result) for result in results]

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[NetworkXFunctionDocModel]:
        r"""Find NetworkX function docs nearest to a query embedding.

        Args:
            query_embedding (list[float]): Query vector (768 dimensions for the
                current schema).
            top_k (int): Maximum number of matches to return.

        Returns:
            list[NetworkXFunctionDocModel]: Closest rows, best match first.
        """
        sql = f"""
            SELECT
                document_embedding_id,
                function_name,
                function_document AS document,
                embedding,
                created_at
            FROM {TABLE}
            ORDER BY embedding <=> :query_embedding
            LIMIT :top_k
        """
        rows = self._postgres_client.execute_and_fetch_all(
            sql,
            {'query_embedding': query_embedding, 'top_k': top_k},
        )
        return [NetworkXFunctionDocModel.model_validate(r) for r in rows]
