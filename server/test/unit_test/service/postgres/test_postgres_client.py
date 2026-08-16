from uuid import uuid4

from server.src.service.postgres.postgres_client import PostgresClient


class FakeRowMapping:
    def items(self):
        return [
            ('prompt_request_id', uuid4()),
            ('prompt', 'hello'),
            ('count', 1),
        ]


class FakeRow:
    _mapping = FakeRowMapping()


def test_normalize_row_converts_uuid_values_to_strings() -> None:
    normalized = PostgresClient._normalize_row(FakeRow())

    assert isinstance(normalized['prompt_request_id'], str)
    assert normalized['prompt'] == 'hello'
    assert normalized['count'] == 1
