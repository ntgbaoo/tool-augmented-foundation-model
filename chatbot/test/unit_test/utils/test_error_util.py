from chatbot.src.utils.error_util import log_seq_with_limit


def test_log_seq_with_limit_shows_all_when_under_limit() -> None:
    assert log_seq_with_limit(['a', 'b', 'c']) == '[a,b,c]'


def test_log_seq_with_limit_truncates_when_over_limit() -> None:
    names = [f'n{i}' for i in range(12)]
    result = log_seq_with_limit(names, limit=10)
    assert result.startswith('[n0,n1,n2,n3,n4,n5,n6,n7,n8,n9')
    assert result.endswith('2+...]')


def test_log_seq_with_limit_empty() -> None:
    assert log_seq_with_limit([]) == '[]'
