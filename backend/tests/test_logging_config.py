import logging

import pytest


@pytest.fixture
def isolated_agent_logger():
    logger = logging.getLogger("agent")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    for handler in handlers:
        logger.removeHandler(handler)
    yield logger
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    for handler in handlers:
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = propagate


def test_logging_appends_chinese_once_and_ignores_other_loggers(tmp_path, monkeypatch, isolated_agent_logger, capsys):
    from app.common import logging_config

    destination = tmp_path / "log"
    monkeypatch.setattr(logging_config, "LOG_DIR", destination)
    monkeypatch.chdir(tmp_path)
    logging_config.setup_logging()
    isolated_agent_logger.info("中文第一条")
    logging_config.setup_logging()
    isolated_agent_logger.info("中文第二条")
    logging.getLogger("other_business").warning("不应混入")
    text = (destination / "agent.log").read_text(encoding="utf-8")
    assert text.count("中文第一条") == text.count("中文第二条") == 1
    assert "不应混入" not in text
    assert " INFO " in text
    console = capsys.readouterr().err
    assert console.count("中文第一条") == console.count("中文第二条") == 1


def test_logging_rotates_and_keeps_limited_backups(tmp_path, monkeypatch, isolated_agent_logger):
    from app.common import logging_config

    monkeypatch.setattr(logging_config, "LOG_DIR", tmp_path / "log")
    monkeypatch.setattr(logging_config, "MAX_LOG_BYTES", 180)
    monkeypatch.setattr(logging_config, "LOG_BACKUP_COUNT", 2)
    logging_config.setup_logging()
    for index in range(12):
        isolated_agent_logger.info("record-%02d %s", index, "轮转日志" * 15)
    current = tmp_path / "log" / "agent.log"
    assert "record-11" in current.read_text(encoding="utf-8")
    files = sorted(current.parent.glob("agent.log*"))
    assert len(files) == 3
    assert "record-00" not in "".join(path.read_text(encoding="utf-8") for path in files)
