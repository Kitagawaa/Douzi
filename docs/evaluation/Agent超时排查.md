# Agent 超时排查

日期：2026-11-04。模型：`deepseek-ai/DeepSeek-V4.1-Flash`。

结论：**当前可定位为等待模型调用时发生的偶发超时；本轮未复现，尚不能确认硅基流动平台故障，也不能把旧问题判定为已解决。没有修改业务逻辑、模型参数或生产超时。**

## 原始失败现场

- 业务验收会话1688，用户消息316：“我已经说了质量差不好用，我要退了，别再反复问同样的问题了。”
- coref 在2.912秒完成；分类在4.534秒完成；选单在4.536秒完成且正确关联1001；检索在8.942秒完成。
- 此后没有 agent_llm 节点结果，没有工具执行、正文或动作；整轮90.05秒返回通用模型调用失败。约81秒消耗在进入 Agent 后的等待中。
- 触发的是聊天服务的本地90秒总时限。原始记录没有保存该模型请求的HTTP状态、首包时间、尝试次数或平台trace ID，不能将这个 TimeoutError 当成平台明确返回504或429。
- 失败清理已删除原检查点；数据库和SSE保留了问题、会话历史及检索证据，但没有保留当时完整 resolved_query 和模型请求体。

## 复测方法与边界

1. 用消息316之前的数据库对话、当时SSE中的十条知识证据、模拟订单1001重建 Agent State，调用当前 prepare_agent_context 和 request_output_limit，得到6条消息、6个工具、约5348个输入字符及1024的单次输出上限。
2. 重建的 resolved_query 与旧请求可能不同；数据库的最终回答合并形式也可能与原检查点消息不同。因此不能声称按字节复现了历史故障请求。
3. 首次 LangChain 调用捕获新的完整请求体。随后默认模式的两个LangChain调用和两次直调使用相同请求体，SHA-256一致。直调绕过LangChain解析，直接读取平台SSE；HTTP头中的SDK标识等可能不同。
4. 记录HTTP请求次数、连接/TLS/请求发送/响应头时序、首个SSE事件、正文或工具片段、结束原因、用量及平台追踪ID。思考正文不保存，只记录字符数和token计数。
5. 另做系统代理与绕过系统代理的对照。检查发现生产异步客户端和常规httpx客户端都挂载了HTTP代理传输，不根据初始化警告直接推断异步客户端绕过了代理；不记录代理地址或认证信息。
6. 诊断调用设85秒总上限，网络对照设45秒总上限；仅影响临时脚本。生产90秒总时限、coref和多Query的30秒上限保持不变。

## LangChain 与平台直调

单位为秒。前四条为默认思考设置，后两条仅在诊断请求中增加 enable_thinking=false。

| 调用 | 完整返回 | 首个SSE事件 | 思考token | HTTP尝试次数 | 平台trace ID |
| --- | --- | --- | --- | --- | --- |
| langchain_default_1 | 1.454 | 0.659 | 41 | 1 | `ti_gytqc3i8zcilud5695` |
| direct_default_1 | 2.847 | 1.358 | 38 | 1 | `ti_z3kmgtkbzdrozqwq6n` |
| langchain_default_2 | 1.415 | 0.523 | 42 | 1 | `ti_vwisaazebyhx28fcn7` |
| direct_default_2 | 5.720 | 1.574 | 122 | 1 | `ti_c0zynrchpiglp5g7po` |
| direct_no_thinking | 2.175 | 0.723 | 0 | 1 | `ti_umgd74fscw0f5vkt4x` |
| langchain_no_thinking | 2.106 | 0.644 | 0 | 1 | `ti_2vq0e6hw7fmbzo6qv7` |

六次均HTTP 200并正常完成，没有HTTP自动重试或格式解析报错。默认设置的思考token在38～122之间；关闭思考后的两次为0，但默认LangChain两次本身约1.4秒，比本轮关闭思考样例更快，不能据此宣称关闭思考必然降低所有Agent延迟。

LangChain适配器会把reasoning_content与普通正文区别处理，应用运行层只展示普通正文。因此没有用户可见文字不等于平台完全没有返回数据。本轮用原始SSE计数确认了思考片段，但旧超时调用未记录这些时序，不能反推旧故障一定在生成思考。

部分SDK流在读到[DONE]后关闭迭代器，传输trace可出现随关闭触发的body failed事件；在已经正常结束、无异常返回的样例里，不将这类清理事件计为网络请求失败。

## 系统代理对照

四次均使用默认模式、同一请求体，每次创建独立客户端，没有LangChain或自动重试。

| 路径 | 完整返回 | 响应头 | HTTP状态 | 平台trace ID |
| --- | --- | --- | --- | --- |
| system_proxy | 2.916 | 0.666 | 200 | `ti_aa2n29k1sn8d4b22ni` |
| bypass_system_proxy | 3.261 | 0.515 | 200 | `ti_7vqtrfdyfucyvkzeqb` |
| system_proxy_repeat | 2.892 | 0.609 | 200 | `ti_l8u4raoqhmubu099ul` |
| bypass_system_proxy_repeat | 1.882 | 0.503 | 200 | `ti_w29m6j6h8usov8vbz3` |

两种网络路径本轮都正常；没有证据认定系统代理是根因，也不能由这四次排除历史网络抖动。

## 能确认与不能确认的事项

- 能确认：旧请求不是卡在数据库、选单或知识检索；当前LangChain调用链、流解析和同请求体的平台直调都能正常完成。十次对照没有复现90秒超时。
- 不能确认：旧请求是否遇到平台排队、平台长时间生成思考、代理/网络停顿或SDK内部重试；因为旧调用缺少请求级证据。
- 请求级追踪ID支持关联平台日志，官方说明见 https://docs.siliconflow.cn/docs/api/chat-completions-post 。本轮已保存成功调用ID，但它们无法代替旧失败请求的ID。
- 当前不建议仅凭一次失败重写Workflow或继续加大总超时。最有价值的下一步是给生产模型调用补最小日志：开始、首片段、结束/取消、调用耗时、重试次数及平台trace ID。再次发生时才能区分“平台未开始返回”“已经持续返回思考”“中途断流”。具体日志实现另行修改，不把临时诊断包装器加入产品代码。

## 证据与执行

- `/opt/miniconda3/envs/douzi/bin/python -u /tmp/douzi_agent_timeout_probe.py`
- `/opt/miniconda3/envs/douzi/bin/python -u /tmp/douzi_agent_network_probe.py`
- 原始测量记录：`backend/data/evals/ch06_acceptance/2026-11-04/timeout_probe/results.json`、`network_results.json`；本轮复测请求体：同目录 `reconstructed_request.json`，均Git忽略。
- 临时运行输出：`/tmp/douzi_agent_timeout_probe.log`、`/tmp/douzi_agent_network_probe.log`。临时脚本不是长期测试入口。
