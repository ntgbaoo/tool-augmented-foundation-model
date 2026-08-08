from server.src.tasks.example import ping


def test_ping_task_runs_synchronously():
    result = ping.apply()
    assert result.get() == 'pong'
