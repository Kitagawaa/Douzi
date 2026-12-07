# 物流 MCP 接入设计

## 目标

将物流查询迁入独立 MCP 服务，让客服 Agent 通过 HTTP 查询模拟物流数据，跑通动态发现、统一注册、工具执行和对话回复。

本阶段围绕物流查询完成接入，后续依次推进售后 MCP、完整执行治理、审计和建工单确认。

## 方案选择

采用独立物流进程，通过 Streamable HTTP 提供工具。客服每轮获取一次工具清单，同一轮的模型绑定、工具执行和查询提示共用这份清单。

清单按轮获取，便于下一轮发现新增工具，也能减少同一轮重复拉取及清单变化造成的调用差异。

## 调用链路

```text
一轮聊天开始
  → MCP Client 获取物流工具
  → 注册中心合并内置工具与 MCP 工具
  → 同一份清单交给图节点和运行层
  → Agent 调用 query_order，取得 tracking_no
  → Agent 申请 query_logistics
  → 执行引擎通过 MCP Client 调用物流服务
  → ToolMessage → ToolRun → Agent 生成回复
```

用户已提供物流单号时，直接进入物流查询。只有订单号时，先取得订单结果中的物流单号。

## 物流服务

新增 `backend/mcp_servers/logistics_server.py`，作为独立 Python 程序启动。

- 使用官方 MCP Python SDK，通过 Streamable HTTP 提供服务。
- 默认监听 `127.0.0.1:8101`，入口为 `/mcp`。
- 工具名沿用 `query_logistics`，必填参数沿用 `tracking_no`。
- 迁入现有模拟物流数据，返回 `tracking_no`、`status`、`current_location`、`estimated_delivery` 和 `timeline`。
- 工具说明明确订单号与物流单号的区别，模拟数据保持稳定。

预期启动方式如下，工作目录为 `backend`。

```bash
python -m mcp_servers.logistics_server
```

## MCP Client

新增 `backend/app/tools/mcp_client.py`，使用 `MultiServerMCPClient` 管理连接和工具发现。

```python
async def fetch_mcp_tools() -> dict[str, list[BaseTool]]:
    """按服务名称返回本次发现的工具。"""
```

- 当前连接配置只有 `logistics`，URL 从应用配置读取。
- 调用 `get_tools()` 获取已经适配为 LangChain 工具的清单，返回 `{"logistics": [...]}`。
- 清单获取设置超时，失败时记录服务名和错误类型，本轮继续使用其他可用工具。
- 工具执行错误交给执行引擎处理，查询回复依据实际结果生成。

## 注册中心

扩展现有 `backend/app/tools/registry.py` 中的 `ToolSpec`。

```python
source: Literal["builtin", "mcp"] = "builtin"
mcp_server: str | None = None
```

增加合并入口。

```python
async def get_all_specs() -> dict[str, ToolSpec]:
    """合并内置配置与本次发现的 MCP 工具配置。"""
```

- 兼容内置工具的参数模型及 MCP 工具的字典 Schema。
- MCP 工具配置记录所属服务、中文标签、只读权限、超时和重试次数。
- 本阶段两个自建 MCP 服务只提供查询；写操作单独登记并由执行引擎确认。
- 合并时检查重名，冲突的外部工具跳过并告警，保留已有工具。
- 从内置注册清单移除 `query_logistics`，物流调用统一进入 MCP。
- 内置注册与外部清单分别维护，合并结果作为本次运行的独立副本。

## 每轮清单的传递

聊天服务在一轮执行前获取清单，通过 `build_graph()` 的参数绑定到 Agent 节点，并将同一份清单交给运行层。

- `agent_llm` 根据清单和现有业务规则选择模型可见工具。
- `agent_tools` 根据同一清单检查工具申请，再交给执行引擎。
- `runtime` 根据同一清单显示工具中文标签。
- 工具对象作为节点绑定参数传递，检查点只保存对话和业务状态。
- 下一轮聊天重新发现工具；订单选择恢复时，为本次恢复执行重新获取清单。
- 统一从聊天服务进入图执行，清理仅用于旧测试的独立 Agent 入口。

## 执行引擎

扩展现有 `backend/app/tools/engine.py` 的入口。

```python
async def execute_tool_calls(
    tool_calls: list[ToolCall],
    *,
    specs: dict[str, ToolSpec],
) -> list[ToolRun]:
    ...
```

- 调用方必须显式传入本轮清单，模型、工具节点、执行器和运行层统一使用这份配置。
- 执行前校验 MCP 参数，错误说明作为工具结果交回模型。
- 保留完整 `ToolCall` 调用方式，返回的 `ToolMessage` 保留调用编号、状态和 `artifact`。
- MCP 文本内容块整理成模型可读结果，成功与失败按实际状态判断。
- 沿用现有超时、暂时性故障重试和只读并发，补齐 MCP 网络异常处理。
- FAQ 引用编号及低置信度处理继续接收完整的工具结果。

## 配置与依赖

- 新增物流服务 URL、清单获取超时和 MCP 工具执行超时配置，同步 `.env.example`。
- 增加 `mcp`、`langchain-mcp-adapters` 及参数校验所需依赖。
- 依赖版本与当前 LangChain、LangGraph 验证兼容后锁定，接口使用前通过 Context7 核对。

## 验收

1. 输入订单号，先调用内置订单工具，再使用实际返回的物流单号调用 MCP。
2. 直接提供物流单号时，通过 MCP 查询并回答模拟物流结果。
3. 物流服务关闭或超时，回复如实说明无法查询，其他工具仍可使用。
4. 物流服务新增查询工具并重启后，客服下一轮可直接发现并调用，客服无需改配置或重启。
5. 校验错误与执行失败能作为工具结果交回模型，FAQ 的引用和低置信度处理通过回归验证。

## 当前状态

2026-11-08，物流服务、工具发现、每轮清单传递和对话调用已实现。依赖已锁定为 `mcp==1.28.1`、`langchain-mcp-adapters==0.3.0`、`jsonschema==4.26.0`。

## 实施清单

- [x] 物流进程与连接配置。先增加独立进程查询用例，再实现服务与 Client，验证真实 HTTP 返回及连接失败。
- [x] 注册表与执行器。先覆盖字典 Schema、清单合并、参数错误及失败状态，再实现来源配置和完整工具消息处理。
- [x] 对话链路。先覆盖本轮清单共用和订单到物流的顺序，再将清单传入图节点和运行层。
- [x] 验证与检查。运行后端回归，验证服务新增工具后下一轮可见，并记录实际启动命令和结果。

验证命令使用 `/opt/miniconda3/envs/douzi/bin/python -m pytest`，从 `backend` 目录运行。工具对象只作为本轮运行依赖传递，检查点保存对话状态。

## 启动与演示

在两个终端分别执行以下命令。

```bash
cd /Users/Admin/Douzi/backend
/opt/miniconda3/envs/douzi/bin/python -m mcp_servers.logistics_server
```

```bash
cd /Users/Admin/Douzi/backend
/opt/miniconda3/envs/douzi/bin/python main.py
```

前端沿用现有启动方式。在新会话输入“订单1001到哪了”，应依次出现查询订单、查询物流，再回复模拟物流结果。输入“物流单号SF635299210266到哪了”时直接查询物流。

## 验证结果

- 默认全量回归为 744 项通过、11 项跳过，命令为 `/opt/miniconda3/envs/douzi/bin/python -m pytest -q --tb=short -p no:cacheprovider`。精简时移除旧入口的 6 项专属用例，并补充 5 项显式工具清单约束用例。
- 验证覆盖真实 HTTP 查询、断连重试、Server 重启后发现新工具、单轮仅发现一次以及 FAQ 回归。运行全量前启动了原有 PostgreSQL、Milvus 及其依赖容器。
- 真实模型工具选择与完整物流聊天为 5 项通过，命令为 `RUN_LIVE_TESTS=1 /opt/miniconda3/envs/douzi/bin/python -m pytest tests/test_live_tool_call.py -q --tb=short`。价格库存样例调整为仅询问价格和库存，与现有工具分工对应；测试客户端按用例关闭，避免连接跨事件循环复用。
- 精简后统一从图执行，失败结果直接构造完整 `ToolRun`，保留参数校验、超时重试、结果状态和附加数据。
- 本轮精简后的真实模型完整物流聊天为 1 项通过，独立检查覆盖调用方、失败结果、权限和已有测试覆盖。
- 回归出现两条第三方警告，分别涉及 Starlette 的 AnyIO 旧别名和 MCP 设置类型的前向引用。
