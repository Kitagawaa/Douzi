"""配置项目文件日志，目前只为 Agent 执行摘要提供独立输出。"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parents[3] / "log"
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3


def setup_logging() -> None:
    """创建日志目录并配置 agent logger，重复调用不会重复写入。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "agent.log"
    logger = logging.getLogger("agent")
    logger.setLevel(logging.INFO)
    # 只写自己的文件，不再传给 root logger 导致重复输出。
    logger.propagate = False
    if any(
        isinstance(handler, RotatingFileHandler)
        and handler.baseFilename == str(log_path)
        for handler in logger.handlers
    ):
        return

    handler = RotatingFileHandler(
        log_path, maxBytes=MAX_LOG_BYTES,
        backupCount=LOG_BACKUP_COUNT, encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
