"""将用户问题改写成标准问法，并提供检索用同义词。"""

import asyncio
import logging
import re

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

from app.config import settings

logger = logging.getLogger(__name__)

PROMPT = """你是电商客服检索前的问题改写器。只规范问法、补充同义表达，不回答问题，不推测答案或补全未知条件。

standard：将原问题改写为简洁标准问法；已清楚的问题可以保持原样。
- 完整保留型号、品类、数字、金额、时间、地区、否定、限定条件及所有子问题。
- 保留疑问和不确定性，不把用户的猜测变成事实；不要删掉互相比较的时间或条件。
- 不根据型号推测商品类型，不补原文没有的政策、期限、商品状态、起算点或承诺。

expanded：最多 5 个与原问题含义一致的同义词、近义表达或明确别称，只列词组，去重且不重复原词。
- 无可靠同义表达时返回空列表，不为凑数量扩展相关主题、上下位概念、政策名称或答案。
- 不扩展用户明确否定的诉求；保持原有歧义，不猜测“容量”等词具体指什么。
- 同义词必须保持业务动作和所问属性一致：退款不是退税，到账时间不是申请流程或处理进度；输出前删除不等义或不确定的词。

边界示例：
- “东西不想要了还能退不” → standard：“不想要了可以退货吗？”，expanded：[“退回商品”]；不添加“七天无理由”。
- “不要退款，我只想换货” → standard：“不申请退款，只申请换货。”，expanded：[“更换商品”]；不添加“退款”“退换货”。
- “MH-LP999 的容量是多少？” → 保留型号和容量问题；不扩展成电池容量、存储容量，不猜商品类型，expanded 可以为空。
- “下单后7天的价保，是不是从签收那天开始算？” → standard 保留“下单后7天的价保”以及“是否从签收日起算”的疑问，不替用户确定起算规则。
"""


class QueryRewriteResult(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    standard: str = Field(min_length=1, max_length=2000, description='标准问法')
    expanded: list[str] = Field(default_factory=list, description='同义词或近义词，可为空')


def _preserves_values(question: str, result: QueryRewriteResult) -> bool:
    """检查字面型号与数字；否定、条件等语义仍需样例验证。"""
    def models(text):
        tokens = re.findall(r'[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*', text)
        return {token.casefold() for token in tokens if any(c.isdigit() for c in token)}
    def numbers(text):
        return set(re.findall(r'\d+(?:\.\d+)?', text))
    expanded = ' '.join(result.expanded)
    return (models(question) == models(result.standard)
            and models(expanded) <= models(question)
            and numbers(question) == numbers(result.standard)
            and numbers(expanded) <= numbers(question))


async def rewrite(question: str) -> QueryRewriteResult:
    """改写失败就使用原问题；是否启用由调用方控制。"""
    question = question.strip()
    if not question:
        raise ValueError('改写问题不能为空白。')

    try:
        model = ChatOpenAI(
            api_key=settings.chat_api_key,
            base_url=settings.chat_base_url,
            model=settings.chat_model,
            temperature=0,
            timeout=10,
            max_retries=0,
        )

        # 使用 function_calling 按 QueryRewriteResult 定义的字段生成结果，ainvoke 返回已通过 Pydantic 校验的对象。
        model = model.with_structured_output(QueryRewriteResult, method='function_calling')

        # 调用模型生成结果
        result = await asyncio.wait_for(
            model.ainvoke([('system', PROMPT), ('human', question)]),
            timeout=10,
        )
        # 去空格，去重，保持格式，最多 5 个返回词组
        result.expanded = list(dict.fromkeys(word for word in result.expanded if word))[:5]
        # 检查原文的型号或数字是否有被改写
        if not _preserves_values(question, result):
            raise ValueError('型号或数字发生变化。')
        return result

    except Exception as exc:
        # 不重试；取消信号继续传播，其他失败均回退原话。
        logger.warning('问题改写失败，使用原话：%s', type(exc).__name__)
        return QueryRewriteResult(standard=question, expanded=[])
