import server.src.global_config as global_config_module
from server.src.global_config import DEFAULT_LOG_LEVEL, GlobalConfig


def test_global_config_falls_back_for_invalid_log_level(monkeypatch) -> None:
    global_config_module.GlobalConfig._initialized = False
    global_config_module.GlobalConfig.instance = None
    monkeypatch.setenv('LOG_LEVEL', 'NOT_A_LEVEL')

    config = GlobalConfig()

    assert config.log_level == DEFAULT_LOG_LEVEL
