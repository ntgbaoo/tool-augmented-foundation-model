import asyncio
import logging

from langchain_core.embeddings import Embeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed

from chatbot.src.model.document_embedding_model import (
    NetworkXFunctionDocEmbeddedDocument,
    NetworkXFunctionDocModel,
)
from chatbot.src.service.graph.networkX_api_client import NetworkXAPIClient
from chatbot.src.service.postgres.networkX_function_doc_vector_store import (
    NetworkXFunctionDocVectorStorePostgres,
)

_MAX_PARALLEL_EMBEDDINGS = 1


def _is_rate_limit(exc: BaseException) -> bool:
    return isinstance(exc, GoogleGenerativeAIError) and '429' in str(exc)


class NetworkXFunctionsEmbeddingAPIClient:
    r"""Embed allowlisted NetworkX function docs and upsert into the vector store.

    Embeds each allowlisted function doc in parallel (bounded concurrency) with the
    injected embedder, truncates the store, then upserts fresh rows.

    Args:
        networkX_api_client (NetworkXAPIClient): Source of function names and docs.
        networkX_function_doc_vector_store (NetworkXFunctionDocVectorStorePostgres):
            pgvector persistence layer.
        embedder (Embeddings): Embedding client; its output dimension must match
            the pgvector column.
    """

    def __init__(
        self,
        networkX_api_client: NetworkXAPIClient,
        networkX_function_doc_vector_store: NetworkXFunctionDocVectorStorePostgres,
        embedder: Embeddings,
    ) -> None:
        self.networkX_api_client = networkX_api_client
        self.networkX_function_doc_vector_store = networkX_function_doc_vector_store
        self.embedder = embedder

    @retry(
        retry=retry_if_exception(_is_rate_limit),
        wait=wait_fixed(25),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def _embed_one_doc(
        self,
        text: str,
        sem: asyncio.Semaphore,
    ) -> list[float]:
        async with sem:
            return await asyncio.to_thread(self.embedder.embed_query, text)

    def need_to_reset_embedding(self) -> bool:
        r"""Return whether the vector store is missing indexed functions.

        Returns:
            bool: ``True`` when stored row count is below the allowlisted function
                count (empty or stale index).
        """
        return self.networkX_function_doc_vector_store.count() < len(
            self.networkX_api_client.support_networkX_functions
        )

    async def reset_embedding(self) -> list[NetworkXFunctionDocModel]:
        r"""Re-embed all allowlisted NetworkX docs and replace the vector store.

        Embeds documents concurrently via ``asyncio.to_thread``, truncates the
        table, then upserts all rows.

        Returns:
            list[NetworkXFunctionDocModel]: Rows persisted after upsert.

        Raises:
            RuntimeError: If any single document embedding task fails.
        """
        logging.info(
            'NetworkXFunctionsEmbeddingAPIClient: Resetting embedding for NetworkX functions'
        )
        function_docs = [
            (
                function_name,
                self.networkX_api_client.get_networkX_function_code_doc(
                    function_name,
                ),
            )
            for function_name in self.networkX_api_client.support_networkX_functions
        ]
        sem = asyncio.Semaphore(_MAX_PARALLEL_EMBEDDINGS)
        embed_tasks = [
            self._embed_one_doc(document, sem) for _, document in function_docs
        ]
        results = await asyncio.gather(*embed_tasks, return_exceptions=True)

        documents: list[NetworkXFunctionDocEmbeddedDocument] = []
        for (function_name, document), result in zip(function_docs, results):
            if isinstance(result, BaseException):
                logging.exception(
                    'Failed to embed NetworkX function doc for %s',
                    function_name,
                    exc_info=result,
                )
                raise RuntimeError(
                    f'Embedding failed for NetworkX function {function_name!r}',
                ) from result
            documents.append(
                NetworkXFunctionDocEmbeddedDocument(
                    function_name=function_name,
                    document=document,
                    embedding=result,
                ),
            )

        logging.info('NetworkXFunctionsEmbeddingAPIClient: Truncating the vector store')
        self.networkX_function_doc_vector_store.truncate()

        logging.info(
            'NetworkXFunctionsEmbeddingAPIClient: Upserting %d documents into the vector store',
            len(documents),
        )
        return self.networkX_function_doc_vector_store.upsert(documents)
