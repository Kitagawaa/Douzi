"""将客服图的节点记录和执行摘要输出到文件及终端。"""

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from langchain_core.messages import BaseMessage


LOG_DIR = Path(__file__).resolve().parents[3] / "log"
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3


def log_model_input(
    conversation_id: int | None,
    node: str,
    *,
    question: str,
    summary: str | None,
    history: list[BaseMessage],
    step: int | None = None,
) -> None:
    """记录当前问题、摘要和本次选中的历史正文。"""
    record = {
        "conversation_id": conversation_id,
        "node": node,
        "phase": "model_input",
        "model_input": {
            "question": question,
            "summary": summary or "",
            "history": [
                {"role": "user" if message.type == "human" else "assistant", "content": message.content}
                for message in history
            ],
        },
    }
    if step is not None:
        record["step"] = step
    logging.getLogger("agent").info("graph_node %s", json.dumps(record, ensure_ascii=False))


def setup_logging() -> None:
    """创建日志目录并配置 agent logger，重复调用不会重复写入。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "agent.log"
    logger = logging.getLogger("agent")
    logger.setLevel(logging.INFO)
    # 使用自己的文件和终端输出，不再传给 root logger 导致重复记录。
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    if not any(
        isinstance(handler, RotatingFileHandler)
        and handler.baseFilename == str(log_path)
        for handler in logger.handlers
    ):
        handler = RotatingFileHandler(
            log_path, maxBytes=MAX_LOG_BYTES,
            backupCount=LOG_BACKUP_COUNT, encoding="utf-8",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # 文件处理器也是 StreamHandler 的子类，这里只检查普通终端处理器。
    if not any(type(handler) is logging.StreamHandler for handler in logger.handlers):
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)
