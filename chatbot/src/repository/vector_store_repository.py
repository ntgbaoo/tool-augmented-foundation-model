from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from chatbot.src.model.document_embedding_model import (
    EmbeddedDocument,
    VectorStoreEntryModel,
)

TVectorStoreWrite = TypeVar('TVectorStoreWrite', bound=EmbeddedDocument)
TVectorStoreEntry = TypeVar('TVectorStoreEntry', bound=VectorStoreEntryModel)


class VectorStoreRepositoryBase(
    ABC,
    Generic[TVectorStoreWrite, TVectorStoreEntry],
):
    r"""Repository contract for upserting and searching embedded documents."""

    @abstractmethod
    def upsert(self, documents: list[TVectorStoreWrite]) -> list[TVectorStoreEntry]:
        r"""Insert or update indexed documents and return persisted rows.

        Args:
            documents (list[TVectorStoreWrite]): Documents to index; shape depends
                on the concrete repository.

        Returns:
            list[TVectorStoreEntry]: Stored rows including ids and timestamps.
        """

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[TVectorStoreEntry]:
        r"""Return the closest stored documents to a query embedding.

        Args:
            query_embedding (list[float]): Query vector; dimension must match
                the store column.
            top_k (int): Maximum number of results to return.

        Returns:
            list[TVectorStoreEntry]: Nearest neighbors ordered by similarity.
        """

    @abstractmethod
    def count(self) -> int:
        r"""Return the number of documents in the vector store.

        Returns:
            int: Stored row count.
        """

    @abstractmethod
    def truncate(self) -> None:
        r"""Remove all documents from the vector store."""
