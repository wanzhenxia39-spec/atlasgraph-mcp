# GraphRAG MCP Agent Harness

本项目基于 AtlasGraph 和原有 GraphRAG 代码，通过 MCP 提供自然语言图查询。Host 沿用 **拆解问题 → 逐步选工具 → 串行调用 → 汇总回答** 的工作流。每次运行都会检查图结构、限制查询范围、记录来源并验证引用。

[执行隔离、配额、取消和恢复的配置说明](#执行环境与沙箱)

这是个人实习项目归档。GraphRAG 基础代码和底层 Text2Cypher 能力来自原项目团队。AtlasGraph SDK、内部镜像、真实服务地址与凭据需由运行环境提供。

## 运行流程

```mermaid
flowchart TD
    Q[用户问题] --> P[AtlasMCPWorkflow 拆解与依赖检查]
    P --> R[ToolRouter 生成工具和参数]
    R --> G[ToolValidator 检查参数与 GraphSchema]
    G -->|合法调用| C[MCPClient]
    C <-->|SSE + HTTP POST| S[FastMCP Server]
    S --> W[独立工具工作进程]
    W <-->|读取结构和受限查询| DB[AtlasGraph]
    C --> E[EvidenceManager 按记录保存证据]
    E --> V[Verifier 检查来源、字段、引用]
    V -->|下一步或有限补查| R
    V -->|证据充分| A[带证据编号的回答]
    V -->|补查耗尽| I[返回证据不足]
```

| 模块 | 入口和职责 |
| --- | --- |
| 规划 | `src/rag/agent/atlas_mcp_workflow.py` 按数组顺序执行，依赖序号从 1 开始，只能指向先前步骤。兼容旧版字符串数组计划。 |
| 上下文 | `src/rag/common/context.py` 保存最近三轮对话摘要。`src/rag/harness/evidence.py` 按运行和图库隔离 Schema、查询和证据。 |
| 工具保护 | `src/rag/harness/router.py`、`guard.py`、`cypher.py` 对模型输出执行 Pydantic、MCP `inputSchema`、只读语法与图结构检查。 |
| 执行 | `src/rag/harness/runtime.py` 限制工具调用等待时间，仅对超时、连接及传输异常重试。`src/rag/mcp/client.py` 管理连接、工具发现和请求收发。 |
| 验证 | `Verifier` 检查记录来源与覆盖范围。空结果允许同库补查，引用缺失或越界时直接显示已验证记录。 |
| 观测 | `RunTrace` 记录规划、路由、执行、模型用量、验证、补查和最终状态。 |

## 本地验证

在项目根目录用 Python 3.12 或 3.13 建立环境。下面的测试使用本地模型响应和图数据库替身，实际启动 FastAPI、FastMCP 与 SSE 客户端。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r docker/tmpfiles_root/requirements_mcp.txt
python -m pip install pytest pytest-asyncio fastapi==0.115.11
python -m pytest -q
```

`tests/test_mcp_sse.py` 演示了三步查询及一次 `EXPLAIN` 失败后的修复。`tests/test_harness.py` 覆盖方向、白名单、写操作、参数校验、超时、补查、跨轮隔离和无效引用。

`tests/test_sandbox.py` 验证进程、文件、出站和超时清理。SSE 测试会在模型中断后用全新的 Host 恢复。安装本地 driver3、grpcio、grpc-interceptor 和 protobuf 后，`tests/test_atlas_rpc.py` 还会连接本地模拟 gRPC 服务验证 SDK 取消协议。没有 SDK 时该项自动跳过。

## 连接真实服务

Server 需要与 `driver3` 兼容的 AtlasGraph SDK 和数据库。Host 使用 `CHAT` 对应的模型做规划、路由与汇总，Server 使用 `LLM` 对应的模型生成 Cypher。两个模型端点都应兼容 `POST /chat/completions`，完整的 `*_url` 优先于 `*_base`。

```sh
cp -n config/config.example.yaml config/config.yaml
```

在 `config/config.yaml` 中填写图库地址、只读账号、模型地址和模型名，把业务图库名加入 `Harness.allowed_databases`。示例仅开放 `project`。客户端和独立 MCP 服务加载配置时跳过全局任务库初始化。真实配置由 Git 忽略。

**终端一** 启动独立 MCP Server。示例 `RAGServer.mcp_port` 为 `21032`。

```sh
PYTHONPATH=src python src/rag/mcp/server.py --rag_config config/config.yaml
```

**终端二** 启动 Host。输入 `quit` 关闭会话。

```sh
PYTHONPATH=src python src/rag/mcp/client.py --rag_config config/config.yaml http://127.0.0.1:21032/sse
```

传入 `--question` 可以执行一次后退出，`--json` 输出 `run_id`、`status`、`answer`、`evidence` 和 `metrics`。

```sh
PYTHONPATH=src python src/rag/mcp/client.py --rag_config config/config.yaml \
  --question '获取 project 图库的 Schema，生成查询所有 Entity 节点的 Cypher 并执行' \
  --json http://127.0.0.1:21032/sse
```

另有两个入口可选，同一端口只需启动一个服务。

- `PYTHONPATH=src python src/rag/agent/atlas_mcp_workflow.py --rag_config config/config.yaml` 会在同一进程启动临时 MCP 服务，执行示例问题并关闭。支持 `--question` 与 `--json`。
- `PYTHONPATH=src python src/rag/service/service.py --rag_config config/config.yaml` 通过 FastAPI 主服务的 `app_port` 挂载同一 SSE 应用，保留原有文档处理、向量检索、混合检索和问答接口。该入口会初始化 GraphRAG 全局任务库，需要原项目完整依赖、相应数据库权限与 Embedding 服务。历史依赖清单位于 `docker/tmpfiles_root/`，原 Docker 构建还依赖兼容的 `BASE_IMAGE`、SDK wheel 和字体。

## 执行环境与沙箱

Host 和 Server 都从各自的 `Harness.sandbox` 加载限制。启动脚本和工作进程需要 Linux 或 macOS，Windows 可在 Linux 容器中运行。原来的串行执行、Schema 检查和证据验证都保留。

- **Host** 的交互式 CLI、单次 CLI 和 demo 每问启动一个独立进程，重新建立 SSE 会话。只带入最近三轮会话摘要、CHAT 配置与指定的 MCP 端点。直接在 Python 内注入客户端调用 `AtlasMCPWorkflow.run()` 时，Host 仍在调用方进程运行。需要相同隔离时使用 `rag.harness.sandbox.run_host`。
- **Server** 的四个工具都经 `rag/mcp/server.py` 注册，由 `rag/harness/sandbox.py` 启动短生命周期的工作进程运行 `rag/mcp/tools.py`。独立服务和 FastAPI 挂载入口共用这一层。限制不覆盖旧的 `/ws/complete`、上传或建库流程。
- **进程边界** 使用新的进程组、空白临时工作目录、最小环境和有上限的 JSON 管道。数据库连接信息只传给工具进程，只有 Text2Cypher 工具接收生成模型的密钥。正常结束或超时回收后删除工作目录。Python 审计钩子限制文件写入、网络目标和创建子进程。原生库可能绕开这类钩子，进程之间也共享操作系统用户。不要用它执行任意用户脚本。
- **网络边界** 在调用前精确匹配 `host:port`。独立进程只使用当前角色对应的目标。模型和 MCP 的 HTTP 客户端不使用环境代理，不跟随重定向。请同步修改示例白名单和实际端口，含启用的 Langfuse 地址。`[]` 禁止出站，`null` 仅按各角色配置的地址限制。使用下面的独立容器部署可对原生 SDK 同时施加网络限制。

| 参数 | 默认值 | 生效范围 |
| --- | --- | --- |
| `max_workers` | 4 | 单个 MCP 服务进程并发执行的工具数，超额直接拒绝 |
| `cpu_seconds` | 60 | 每个工作进程累计 CPU 秒，内核通过 `RLIMIT_CPU` 限制 |
| `memory_mb` | 1536 | Linux 使用 `RLIMIT_AS` 限制虚拟地址空间，macOS 每 50 ms 检查进程峰值 RSS，存在采样延迟 |
| `max_payload_mb` | 16 | 单次进程输入、输出、单个文件和单个快照的大小上限 |
| `run_timeout_s` | 300 | Host 单次执行时限，CLI 父进程另为进程启动和退出预留清理时间 |
| `cancel_grace_s` | 3 | 收到取消后留给工作进程的清理时间，超过后强制结束进程组 |
| `tagged_query_cancel` | true | 为查询和 EXPLAIN 添加随机注释，超时后尝试精确取消 |
| `checkpoint_ttl_s` | 0 | 快照有效秒数，0 关闭，最多 7 天 |

### 数据库取消链路

客户端取消工具时通过 MCP 发送 `notifications/cancelled`。服务端工具超时或收到取消时，父进程对工作进程组先发 `SIGTERM`，清理超时再发 `SIGKILL`。进程内的 `db_timeout_s` 还单独限制连接、Schema 读取、查询和 EXPLAIN 操作。

`rag/mcp/atlas.py` 使用 driver3 的 `Exec.future`，优先取消正在执行的 RPC。对已加标记的语句，再调用 `ListQueries`，仅在同一图库中有且仅有一条运行中或排队中的描述与完整标记语句相符时，以该 ID 调用 `KillQuery`。不按开始时间或相似文本猜测查询。仅在返回的 ID 与描述都匹配时报告 `kill_confirmed`。

该功能需要兼容的 driver3、图库支持块注释、保留完整查询描述以及相应权限。若图库不支持，设置 `tagged_query_cancel: false` 仍可取消 RPC 并回收本地进程。遇到 `no_unique_match`、`cancel_unconfirmed`、权限不足或进程突然退出，远端查询可能仍在运行。建议同时在图库配置原生执行时限。不要为取消查询给业务账号授予全库管理员权限。

### 恢复未完成的问答

仅在 Host 配置中把 `Harness.sandbox.checkpoint_ttl_s` 设为例如 `3600`。规划成功及各步骤通过验证后，Host 会原子写入 `<output_dir>/logs/harness/checkpoints/<run_id>.snapshot`。失败或中断后可用原任务编号恢复。进程异常退出前来不及打印编号时，可从文件名获取。

```sh
PYTHONPATH=src python src/rag/mcp/client.py --rag_config config/config.yaml \
  --resume "$RUN_ID" --json http://127.0.0.1:21032/sse
```

恢复时新建进程和连接，检查 HMAC、时效、端点、工具描述、策略及实时 Schema，再从第一个未完成的步骤继续。成功和证据不足均结束任务并清除快照，过期文件在下次启用快照的执行或恢复时清理。保留原 Trace，每次恢复产生单独的 `<run_id>-resume-*.json`。恢复沿用原问题和已验证结果，数据库行内容可能已经变化，需要最新数据时请重新提问。未完成的只读调用可能重做。

快照含原问题、历史、计划和查询数据，即使 `trace_content` 关闭也一样。目录权限为 0700，快照和签名密钥权限为 0600，HMAC 不加密数据。请使用受控的个人目录或加密卷，勿将快照目录映射给其他用户。恢复仅覆盖工作流状态，不还原进程内存或数据库事务。

### 独立 Docker 沙箱部署

`docker/compose.sandbox.yaml` 运行非 root MCP 服务，使用只读根文件系统、有限大小的临时挂载、禁用额外权限和独立内部网络。服务容器没有默认外网路由，图数据库与生成模型各经一个固定 TCP 转发服务访问。只在宿主机回环地址发布 SSE 入口。Host 在宿主机运行。

1. 将本地授权的 `atlasgraph-*.whl` 放到 `docker/tmpfiles_root/`，构建时安装。无 SDK 时可以验证启动和工具发现，真实查询需先提供 SDK 并重新构建。含 SDK 的镜像仅供授权环境使用。
2. 准备专用 Server 配置，保留示例 `output_dir: ./` 和 `mcp_port: 21032`，确保容器用户 65532 可读取挂载文件。填写只读账号、图库名和模型参数。设置 `RAGServer.graph_url: graph:22111`、`LLM.llm_url: null`、`LLM.llm_base: http://model:8000/v1`，将 `Harness.sandbox.allowed_endpoints` 设为 `["graph:22111", "model:8000"]`。示例适用于 HTTP 模型。使用 TLS 时需保证证书与目标主机名一致。
3. 在项目根目录执行以下命令。默认将图服务和生成模型转到宿主机端口 22111 和 8000。可以用 `GRAPH_HOST`、`GRAPH_PORT`、`MODEL_HOST`、`MODEL_PORT` 改为内网目标。

```sh
export MCP_CONFIG="$PWD/config/config.local.yaml"
docker compose -f docker/compose.sandbox.yaml config --quiet
docker compose -f docker/compose.sandbox.yaml up -d --build
docker compose -f docker/compose.sandbox.yaml ps
```

使用前面的 Host 命令连接 `http://127.0.0.1:21032/sse`。Host 的配置文件仍用 `config/config.yaml`，白名单中需包含 MCP 和 CHAT 地址。通过 `MCP_CPUS`、`MCP_MEMORY`、`MCP_PIDS` 调整服务容器的总配额，默认 2 核、3 GiB、256 个进程或线程。所有工具共享该总配额。结束后运行 `docker compose -f docker/compose.sandbox.yaml down`。

旧的 `docker/run_docker.sh` 仍启动完整 FastAPI 服务，默认绑定回环地址并增加总资源限制。可用 `RAG_CPUS`、`RAG_MEMORY`、`RAG_PIDS`、`RAG_BIND` 和 `RAG_NETWORK` 调整。它保留原服务的上传和网络能力，默认使用 bridge 网络。

## 工具与证据

| MCP 工具 | 主要输入 | 输出与约束 |
| --- | --- | --- |
| `get_schema` | `database` | `vertices`、`edges`。从 `SHOW VERTEX` 和 `SHOW EDGE` 读取允许访问的结构，数据库错误通过 MCP 工具异常返回。 |
| `text2cypher` | `database`、`query`、`schema` | Host 注入同库 Schema。Server 使用实时结构复核，生成后最多校验三轮，每轮通过只读检查才提交 `EXPLAIN`。返回 `cypher`、`repairs` 和 `llm_calls`。 |
| `execute_cypher` | `database`、`cypher` | 依赖生成步骤时直接使用已校验的语句。Server 独立复核查询，返回 `query`、`columns`、`rows`。 |
| `get_multi_hop_paths` | `database`、`subjs_with_label`、`depth`、`limit` | 起点形如 `[["张三","Entity"]]`，按出边遍历并排除 `Extract`。逐条核对起点、路径长度与有向关系。 |

成功结果含 `success` 和 `database`。每条证据带有 `run_id`、`evidence_id`、`step`、`source_tool`、`database`、`query` 和 `content`。例如回答中的 `[ev_003]` 对应同一次运行的第三条证据。`success` 表示通过结构和引用检查，`insufficient` 表示有效记录不足，`failed` 表示执行或验证失败。引用检查验证编号、步骤和来源，文本的语义准确性仍需结合原始记录判断。

## 策略和追踪

- `Harness.allowed_vertices` 和 `allowed_edges` 为 `null` 时采用实时 Schema，列表表示允许的标签，空列表禁止该类标签。过滤节点时同步移除相关关系。
- `execute_cypher` 采用 Lark 解析受限的 `MATCH ... RETURN` 语法，支持显式点边类型、属性、条件、固定路径、常用聚合、排序及 `LIMIT`。过程、写操作、动态标签、任意函数和拼接多条语句会被拒绝。变长路径请用多跳工具。`max_depth` 上限为 5，`max_rows` 上限为 100，省略 `LIMIT` 时自动添加行数限制。
- `max_steps`、`route_attempts`、`tool_retries` 和 `max_replans` 控制计划长度、参数生成次数、临时失败重试和空结果补查预算。`llm_timeout_s`、`tool_timeout_s`、`db_timeout_s` 单位为秒。工具超时会触发进程组清理，数据库取消条件见上文。
- 默认写入 `<output_dir>/logs/harness/<run_id>.json`，记录阶段、耗时、次数和模型报告的 Token 用量。`trace_content: true` 额外记录原问题、计划、参数、工具结果和最终回答。
- 可选 Langfuse 导出使用 `python -m pip install langfuse==3.15.0`。设置 `LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`、`LANGFUSE_BASE_URL`，再启用 `Harness.langfuse`。导出沿用相同的 `trace_content` 设置。
