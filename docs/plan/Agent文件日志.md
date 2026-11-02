# Agent 文件日志设计与实施计划

> 状态：已完成。最终相关53项、后端全量599项通过，实际文件与Git忽略检查通过；独立评审发现的摘要遗漏已修复并回归验证。使用 Superpowers executing-plans 和测试验证；不提交或推送。

## 目标与范围

项目根目录log/作为统一日志目录，本次只接入agent.log。使用Python标准logging，不引入新依赖，不修改已有业务日志、不增加图节点、数据库表或检查点日志文件。

每次图执行记录一条摘要；success仅表示图成功完成，不表示后续数据库消息保存成功。已存在的service与API错误处理保持原状。

## 文件设计

- 新增backend/app/common/__init__.py和logging_config.py，提供setup_logging()。
- main.py启动时初始化一次；重复调用不重复挂同文件的handler。
- graph/runtime.py收集必要字段，在图执行try/except/finally中统一输出。
- .gitignore增加/log/，包含当前文件和轮转备份。
- 新增配置行为测试；在现有runtime测试中补摘要与取消/错误/超限验证。

## 配置

固定定位项目根目录log/，自动创建目录，UTF-8追加。
仅配置名为agent的logger，INFO级别，propagate=False，不接管root或其他业务。
RotatingFileHandler：maxBytes=5*1024*1024，backupCount=3。
日志前缀为时间和级别，正文为graph_run及单行JSON摘要。

## 摘要与时机

字段：conversation_id、status、intent、route、nodes、tools、agent_steps、tokens_used、token_usage_estimated、elapsed_ms、stop_reason、error_type。
nodes只表示已返回更新的节点，循环节点保留重复次数；不声称能定位尚未返回结果的失败节点。
tools只保留ToolMessage的名称和结果状态，不记录参数、原文或artifact。
其余数据仅从本轮节点更新的白名单字段取得，不打印State、用户文本、模型正文或原始异常信息。
用量不包含分类调用，也不猜测失败模型调用尚未回报的token。

成功图结束且完整答案校验通过后记录，然后才将内部answer交给service保存。
失败记录error及异常类型并继续抛错；流式关闭或任务取消记录cancelled，保留现有取消传播及资源清理。
正常超限并固定收尾仍是success，同时stop_reason注明限制原因；输出截断按现有语义报error。
图成功后调用方保存失败，不再把已完成的图日志改为取消，不额外记录第二条。

## 实施任务

- [x] 先补文件追加/中文/重复初始化/轮转及runtime日志行为测试，观察失败。
- [x] 实现配置和main初始化，加入Git忽略；统一runtime摘要。
- [x] 运行相关回归与后端非live全量，确认原流式/保存/取消行为不变。
- [x] 用实际日志文件演示成功、错误、取消；检查日志不含正文和工具参数，确认git check-ignore。
- [x] 独立只读评审，更新结果与过程。

验证：
```bash
/opt/miniconda3/envs/douzi/bin/python -m pytest backend/tests/test_logging_config.py backend/tests/test_graph_runtime.py backend/tests/test_chat.py -q --tb=short -p no:cacheprovider
/opt/miniconda3/envs/douzi/bin/python -m pytest -m 'not live' -q --tb=short -p no:cacheprovider
git check-ignore log/agent.log log/agent.log.1
```

## 开发记录

- 用户：“先不用去折腾之前的代码了，我们现实现这个agent log”“新增一个common/吧，logging配置放到这里”“实现吧”。
- 设计记录为本文件；只增通用配置文件及Agent摘要，历史模块不迁移。
- 已通过Context7核对RotatingFileHandler参数、追加与轮转行为、Logger传播和重复输出规则。


### 实现与验证

- common/logging_config.py统一配置agent logger；main启动初始化，runtime只收集白名单摘要，图正常结束/失败/取消时统一记录一次。
- 已采用UTF-8追加、5MiB轮转及3份备份，路径锚定项目根目录；/log/覆盖备份，git check-ignore已确认。
- RED：新增配置与摘要测试8 failed、10 passed。
- 首轮实现后日志已写出，但测试fixture拿到了setup阶段的records旧引用；改为实时读取caplog.records，保持生产逻辑不变。补任务取消路径后相关51 passed。
- 后端非live全量597 passed、13 deselected、1条既有Starlette/AnyIO弃用警告。
- 实际agent.log由测试运行产生，可解析出success、error、cancelled记录；未出现PRIVATE_QUESTION/ARGUMENT/ANSWER/RESULT/ERROR测试标记。
- 本次使用受控HTTP经过实际SDK验证日志，不额外调用真实模型，也不改动前端。
- 正常固定收尾的限制原因与已回报用量已验证；图成功后关闭消费者不重复记录取消。


### 最终评审与修复

- 独立评审发现：同一节点返回多个工具结果时，若在citations或第一个tool_result处关闭流，会漏记尚未逐条转发的已完成结果。
- 新增两种关闭点回归，先观察工具列表为[]或仅1个而非2个的失败；将工具摘要收集移到任何yield之前，两个用例均转绿。
- 最终相关53 passed；后端非live全量599 passed、13 deselected、1条既有依赖弃用警告。评审其余配置、传播、输出时机和隐私字段检查未发现阻断问题。
- 只修复日志摘要收集顺序，原有SSE转发顺序与业务状态不变；不重复发起评审，使用失败用例与全量回归验证修复。

### 使用与交付

按README启动后端，正常聊天即写入项目根目录log/agent.log；当前文件包含验证产生的记录。

从项目根目录查看：
```bash
tail -f log/agent.log
```

日志采用UTF-8追加，约5MiB轮转，保留agent.log.1至agent.log.3。目录自动创建，不需要提交空目录或日志文件。
代码、设计文档和Git忽略规则保留在当前分支，未提交、推送或合并。未接入其他业务日志或检查点操作日志。
