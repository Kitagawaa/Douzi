"""历史对话抽取的范围参数、模型输出与 API 响应。"""

from datetime import date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HistoryQuery(BaseModel):
    """筛选可选；未设置时由调用方分页读取全部会话。"""

    start_date: date | None = None
    end_date: date | None = None
    limit: int | None = Field(default=None, ge=1, le=10_000)

    @model_validator(mode="after")
    def validate_dates(self) -> "HistoryQuery":
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("开始日期不能晚于结束日期。")
        # 结束日期需要加一天才能转换为不包含上界的查询范围。
        if self.end_date == date.max:
            raise ValueError("结束日期过大，无法计算次日边界。")
        return self

    def time_bounds(self) -> tuple[datetime | None, datetime | None]:
        """按上海自然日生成左闭右开边界，包含所选结束日期的全天。"""
        timezone = ZoneInfo("Asia/Shanghai")
        start = datetime.combine(self.start_date, time.min, timezone) if self.start_date else None
        end = datetime.combine(self.end_date + timedelta(days=1), time.min, timezone) if self.end_date else None
        return start, end


class ExtractedQa(BaseModel):
    """一条候选及其准确来源；不允许空问答或模型附加字段。"""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    conversation_id: int = Field(gt=0, strict=True)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class QaExtraction(BaseModel):
    """结构化模型输出，空列表表示没有可复用知识。"""

    model_config = ConfigDict(extra="forbid")

    items: list[ExtractedQa]


# 列表筛选与响应共用状态定义，拒绝任意字符串状态。
CandidateStatus = Literal["extracted", "kept", "discarded", "approved", "rejected"]


class ExtractionResult(BaseModel):
    """本次抽取的已提交统计；部分完成时同时返回 warning。"""

    batch_no: str
    selected: int
    processed: int
    skipped_conversations: list[int]
    extracted: int
    kept: int
    discarded: int
    warning: str | None = None


class CandidateRead(BaseModel):
    """暂存候选的保存内容，不推测对应正式知识块的向量化状态。"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    batch_no: str
    source_ref: str | None
    question: str
    answer: str
    status: CandidateStatus
    created_at: datetime


class CandidateList(BaseModel):
    items: list[CandidateRead]
    total: int


class ApprovalResult(BaseModel):
    """原文已采纳；完成数未知时为 None，不能误报为 0。"""

    imported: int
    vectorized: int | None
    warning: str | None = None


class SourceMessageRead(BaseModel):
    """来源对话中用于抽取的正文，不暴露用户标识或工具调用数据。"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class SourceConversationRead(BaseModel):
    conversation_id: int
    messages: list[SourceMessageRead]
