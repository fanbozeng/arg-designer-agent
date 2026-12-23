# 第五章 多智能体通信拓扑自动优化与评测管理平台设计与实现（`TopoOpt-MAS`）

前两章分别从固定规模在线剪枝（`SparoDAG`）与动态规模离线偏好生成（`OrthoDAG`）两个维度验证了有向无环通信拓扑优化在推理精度、Token 经济性与对抗鲁棒性上的显著收益。然而，在实际算法研发与业务交付场景中，仅靠离线命令行脚本难以直观观察不同拓扑引擎的 DAG 结构差异、动态增删专家角色池、安全隔离恶意代码生成以及实时审计多维 API 成本。为此，本章面向专业硕士工程落地需求，设计并实现了多智能体通信拓扑自动优化与评测管理平台 **`TopoOpt-MAS`**，将双范式算法引擎、轻量级训练管理、隔离代码沙箱与安全成本审计封装为一体化 B/S 架构 Web 系统。

## 5.1 系统需求分析

### 5.1.1 功能性需求分析

平台面向三类典型用户角色实施基于角色的访问控制（RBAC）：**系统管理员（`admin`）**负责底座模型配置、专家角色池管理与模型权重发布；**算法研发/评测人员（`researcher`）**负责双引擎推理调试、轻量训练任务提交、安全沙箱校验与隐蔽对抗压测；**只读访客（`viewer`）**可浏览系统总览、拓扑快照与成本审计报表但无权修改系统状态。围绕核心业务闭环，平台梳理出六大功能模块（用例关系见 `图 5.1`）：

1. **模型底座与专家角色池管理**：支持多厂商 OpenAI 兼容模型（`qwen-flash`、`qwen-plus`、`DeepSeek-V4.1-Flash` 等）的接入、参数（温度、最大输出长度、思考开关）配置与启停；支持按领域（`code`、`math`、`qa`）对专家角色执行增删查改（CRUD）与 `384` 维语义向量自动入库，支撑第四章 `OrthoDAG` 的 $O(1)$ 角色池热扩展免重训。
2. **双引擎拓扑推理与 DAG 实时可视化工作台**：输入代码、数学或问答任务查询，支持单独运行或并排对比 `SparoDAG`（平台引擎标识 `DAGMA-EGRPO`）、`OrthoDAG`（平台引擎标识 `DAG-DPO-ARG`）及原生未去重基线；前端实时渲染有向无环节点与边结构、孤立跳过节点标识、零重复角色状态、单题建图延迟与逐轮协作轨迹。
3. **轻量化训练任务与权重版本管理**：统一触发与追踪在线剪枝与纯 CPU 离线偏好对齐训练作业（记录样本量、CPU 耗时、终态损失与收敛曲线 JSON），支持权重版本的冻结、一键发布（`publish`）与回滚切换。
4. **代码安全沙箱执行与单测校验**：自动提取生成代码中的 HumanEval 风格 `>>>` 文档测试与 MBPP+ 风格 `assert` 断言语句，在独立隔离子进程中执行校验，防止无限循环或异常代码阻塞主服务。
5. **隐蔽对抗注入压测**：模拟测试期单节点隐蔽误导攻击（`faulty_agents = 1`），并行对比两类优化引擎与原生基线的污染拦截能力，生成对抗体检记录。
6. **Token 成本审计与操作日志看板**：自动留存每次推理、训练、沙箱校验与对抗压测的操作角色、Prompt/Completion Token、API 调用次数与拦截统计，提供多维审计查询。

> **[插图占位：`图 5.1` `TopoOpt-MAS` 平台核心角色与六大功能模块用例图]**

### 5.1.2 非功能性需求分析

- **低延迟建图响应**：单题 CPU 拓扑生成延迟需控制在 `10 ms` 以内，不成为秒级 LLM API 调用链路的瓶颈；
- **执行隔离与防阻塞安全**：对大模型生成的不可信 Python 代码必须通过独立子进程隔离（`python -I`）配合硬超时强杀（`TimeoutExpired`），确保死循环或恶意脚本 `100%` 终止且主 Web 服务零阻塞；
- **权限边界与数据持久化**：所有写接口须校验请求头 `X-User-Role` 实施 RBAC 拦截（越权统一返回 HTTP `403`）；全部配置、快照与审计记录持久化至轻量关系数据库，支持重启零丢失。

## 5.2 系统总体架构与数据库设计

### 5.2.1 四层 B/S 总体架构设计

`TopoOpt-MAS` 采用清晰的四层 B/S 架构设计（见 `图 5.2`）：
1. **表现交互层（`frontend/`）**：基于原生 HTML5 + CSS3 + 模块化 JavaScript（`index.html`、`styles.css`、`app.js`）构建响应式 Web 控制台，集成交互式 DAG 拓扑图渲染、收敛曲线展示、RBAC 角色切换器与多维成本审计大屏；
2. **异步服务与鉴权层（`backend/app.py`）**：基于 **FastAPI** 提供 17 个标准化 RESTful 接口（涵盖 `/api/health`、`/api/overview`、`/api/models`、`/api/roles`、`/api/infer`、`/api/train`、`/api/checkpoints`、`/api/sandbox/run`、`/api/adversarial/test`、`/api/audit` 等），统一封装 RBAC 权限校验依赖与静态资源托管；
3. **双范式拓扑算法引擎层（`backend/engines.py`）**：以统一适配器接口热插拔集成第三章固定规模剪枝引擎与第四章动态正交生成引擎，输出标准化 `dag_json`（节点列表、有向边、跳过标记、重复计数）与 `trace_json`；
4. **安全沙箱与持久化存储层（`backend/sandbox.py`、`backend/db.py`）**：由隔离式 Python 子进程沙箱承担不可信代码校验，由 SQLite 数据库（`data/topoopt_mas.db`）持久化 6 张核心业务表。

> **[插图占位：`图 5.2` `TopoOpt-MAS` 平台四层 B/S 总体架构图]**

### 5.2.2 数据库概念与逻辑表设计

围绕“模型—角色—训练—权重—推理—审计”全生命周期，平台在 `backend/db.py` 中设计了 **6 张规范化关系数据表**（实体关系见 `图 5.3`，详细表结构汇总见 `表 5.1`），并在系统启动时通过 `init_db()` 自动建表并初始化 3 组主流模型配置与 15 名跨 `code / math / qa` 领域专家角色种子数据。

> **[插图占位：`图 5.3` `TopoOpt-MAS` 核心数据库 E-R 图]**

**表 5.1：`TopoOpt-MAS` 平台 6 张核心数据库表结构汇总**

| 序号 | 数据表名 | 核心字段清单 | 主键与唯一约束 | 业务职责 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `llm_model_config` | `id`, `name`, `provider`, `base_url`, `temperature`, `max_tokens`, `enable_thinking`, `is_active`, `created_at` | `PK(id)`, `UNIQUE(name)` | 管理多模型底座配置与受控采样参数 |
| 2 | `expert_role_pool` | `id`, `domain`, `role_name`, `description`, `embedding_dim` (`384`), `embedding_norm`, `is_anchor`, `created_at` | `PK(id)`, `UNIQUE(domain, role_name)` | 管理分域专家角色库、锚点标记与嵌入元信息 |
| 3 | `train_job` | `id`, `job_name`, `engine`, `domain`, `train_samples`, `status`, `cpu_seconds`, `final_loss`, `curve_json`, `created_at` | `PK(id)` | 记录双引擎轻量化训练作业、CPU 耗时与收敛曲线 |
| 4 | `model_checkpoint` | `id`, `version_tag`, `engine`, `domain`, `param_count`, `is_published`, `is_frozen`, `metrics_json`, `created_at` | `PK(id)`, `UNIQUE(version_tag)` | 管理训练权重版本冻结、发布与历史指标 |
| 5 | `topo_inference_log` | `id`, `engine`, `domain`, `query_text`, `num_nodes`, `num_edges`, `skipped_nodes`, `duplicate_roles`, `latency_ms`, `short_circuit`, `dag_json`, `trace_json`, `created_at` | `PK(id)` | 留存每次拓扑推理的 DAG 快照、跳过/重复统计与延迟 |
| 6 | `cost_audit_record` | `id`, `operator_role`, `action`, `engine`, `domain`, `prompt_tokens`, `completion_tokens`, `api_calls`, `faulty_injected`, `faulty_intercepted`, `detail`, `created_at` | `PK(id)` | 审计多维 Token 成本、API 次数与对抗拦截记录 |

## 5.3 核心功能模块详细设计与实现

### 5.3.1 模型底座与专家角色池管理模块

模型配置接口（`GET/POST/DELETE /api/models`）仅允许 `admin` 角色执行新增与删除操作，防止普通研发人员误改线上受控推理参数（如关闭思考模式 `enable_thinking = 0` 与 `max_tokens = 1000`）。专家角色池接口（`GET/POST/DELETE /api/roles`）按 `domain`（`code`、`math`、`qa`）分组管理自然语言职责描述与领域锚点标记（`is_anchor`）；新增专家角色后系统自动登记其 `384` 维归一化向量属性，第四章 `OrthoDAG` 引擎借助语义内积打分即可在推理期立即纳入新角色而无需重新训练。

> **[插图占位：`图 5.4` 模型底座与专家角色池管理界面截图]**

### 5.3.2 双引擎拓扑推理与 DAG 实时可视化工作台

推理接口 `POST /api/infer` 接收用户指定的拓扑引擎（`SparoDAG` / `OrthoDAG`）、领域与任务查询文本，并支持开启 `compare_baseline = true` 同步运行未去重原生基线对照。引擎前向生成有向无环图后，后端计算节点数、有向边数、物理跳过节点数（`skipped_nodes`）、重复角色数（`duplicate_roles`）与单题毫秒级延迟（`latency_ms`），同步写入 `topo_inference_log` 与 `cost_audit_record`。前端可视化工作台直观绘制节点有向边、高亮锚点与休眠跳过节点，并以对照卡片展示原生基线的同质角色克隆问题。

> **[插图占位：`图 5.5` 双引擎拓扑推理与 DAG 实时可视化工作台界面截图]**

### 5.3.3 轻量化训练任务与权重版本管理模块

训练作业接口（`GET/POST /api/train`）支持研发人员按引擎与领域提交小样本训练任务（如工作一 40 题在线 `CE-GRPO` 或工作二 30 题 `LexPref-Pool` + 纯 CPU `15.36 秒` `Bal-GraphDPO`），并将各步 `dagma_h` / `avg_edges` 或两阶段 `SFT/DPO` 损失轨迹序列化存入 `curve_json` 供前端实时绘制。权重版本管理接口（`GET /api/checkpoints`、`POST /api/checkpoints/{ckpt_id}/publish`）限定仅 `admin` 可执行线上版本发布，自动保证同一引擎同一领域仅存在唯一激活发布版本。

> **[插图占位：`图 5.6` 轻量化训练任务与权重版本管理界面截图]**

### 5.3.4 代码安全沙箱、隐蔽对抗压测与成本审计模块

针对代码生成基准评测中的执行安全风险，`backend/sandbox.py` 实现了轻量级隔离沙箱 `run_in_sandbox()`：首先调用 `extract_internal_tests()` 同步解析 `>>>` 文档测试（自动改写为 `assert (expr) == (expected)`）与 `assert ` 断言语句；随后将待测代码与测试用例写入临时脚本，通过 `subprocess.run([sys.executable, "-I", tmp_path], timeout=timeout_sec)` 在独立隔离模式（禁用用户站点包与环境变量注入）子进程中运行；若触发死循环或挂起，捕获 `subprocess.TimeoutExpired` 立即强杀子进程并返回 `timed_out = True`，同时在 `finally` 块中清理临时文件。

隐蔽对抗压测接口 `POST /api/adversarial/test` 模拟测试期向 1 名工作节点注入误导指令（`faulty_agents = 1`），同步比对双引擎与原生基线的污染拦截结果；成本审计接口 `GET /api/audit` 汇总全部操作记录的 Prompt/Completion Token、API 次数与拦截率，为成本治理提供可追溯依据。此外，平台前端基于 **React 18 + Tailwind CSS v4 + `@xyflow/react` + ECharts** 构建，接入本地 6 大真实基准题库（`HumanEval+`、`MMLU-Pro`、`AQuA-RAT`、`HotpotQA`、`AIME 2025/2026` 与 `GPQA-Diamond`，共 913 道真题），支持实时 `qwen-flash` 分层多智能体协作、标准答案自动判题、历史运行记录回放以及亮/暗双主题一键切换（图 5.1 与图 5.2）。

![图 5.1：TopoOpt-MAS 双引擎实时拓扑工作台（浅色工程模式：6 大真实题库抽取、React Flow 交互式 DAG 画布与标准答案自动判题）](../figures/fig_platform_workbench.png)

![图 5.2：TopoOpt-MAS 双引擎实时拓扑工作台（暗黑极客模式：逐层专家 Trace 耗时瀑布流与 Token 实时审计）](../figures/fig_platform_workbench_dark.png)

## 5.4 系统功能测试与性能测试

### 5.4.1 自动化功能与权限测试

为保证平台各核心链路与安全边界可靠运行，在 `TopoOpt-MAS/tests/test_api_and_sandbox.py` 中基于 FastAPI `TestClient` 与 `pytest` 编写了覆盖全部 6 大模块、RBAC 越权拦截与沙箱超时的 7 组端到端自动化测试。实测执行 `.venv/bin/pytest -q` 全部 **7/7 用例一次性通过（总耗时 `1.06 s`）**，详细结果见 `表 5.2`。

**表 5.2：`TopoOpt-MAS` 平台核心功能与 RBAC / 沙箱自动化测试用例及结果**

| 测试编号 | 测试用例函数 | 覆盖模块与测试场景 | 预期结果 | 实测结果 |
| :---: | :--- | :--- | :--- | :---: |
| TC-01 | `test_health_and_overview` | 健康检查 `/api/health` 与总览 `/api/overview` | 返回 `200`，含 ≥3 模型、≥15 角色与 5 基准 | **通过** |
| TC-02 | `test_rbac_enforcement` | `viewer` 尝试创建角色、`researcher` 尝试建模型 | 越权操作均被 RBAC 拦截，返回 HTTP `403` | **通过** |
| TC-03 | `test_dual_engine_inference_and_baseline_compare` | 双引擎 `/api/infer` 并排对比原生基线 | 双引擎 `duplicate_roles=0`，基线检出重复角色 | **通过** |
| TC-04 | `test_role_hot_expansion_and_cleanup` | `admin` 热新增 `Security Auditor` 角色并清理 | 角色实时入库可查并可干净删除 | **通过** |
| TC-05 | `test_train_and_checkpoint_publish` | 提交 `OrthoDAG` CPU 训练并由 `admin` 发布权重 | 返回 `15.36s` CPU 耗时，权重发布状态更新 | **通过** |
| TC-06 | `test_sandbox_pass_and_infinite_loop_kill` | 正常 `>>>` + `assert` 代码通过；`while True` 死循环强杀 | 正常用例 `is_solved=True`（提取 2 条测试）；死循环 `0.6s` 超时强杀 `timed_out=True` | **通过** |
| TC-07 | `test_adversarial_injection` | 数学域单节点隐蔽注入（`faulty_agents=1`） | 双优化引擎成功拦截污染源，原生基线未拦截 | **通过** |

### 5.4.2 建图性能与安全沙箱压力测试

结合第三、四章纯 CPU 实测建图基准与平台沙箱运行数据，`表 5.3` 汇总了平台核心性能与安全隔离指标。可见双拓扑引擎均达到个位数毫秒级建图响应（相对秒级外部 LLM 推理开销占比不足 `0.2%`），且隔离沙箱能够可靠阻断死循环代码对主服务的阻塞风险。

**表 5.3：`TopoOpt-MAS` 平台建图延迟与安全沙箱压力测试结果**

| 测试维度 | 测试配置 | 实测指标 | 是否达标 |
| :--- | :--- | :--- | :---: |
| `SparoDAG` CPU 建图延迟 | $N = 5 \to 100$ 单线程前向建图 | `0.41 ms` ($N=5$) → **`8.02 ms`** ($N=100$) | 达标（`< 10 ms`） |
| `OrthoDAG` CPU 建图延迟 | 角色池 $|\mathcal{R}| = 5 \to 100$，$O(1)$ 参数恒定 | **`3.69 ms`** ($|\mathcal{R}|=5$) → **`6.35 ms`** ($|\mathcal{R}|=100$) | 达标（`< 10 ms`） |
| 离线偏好对齐 CPU 训练耗时 | 30 题偏好池，40 轮（25 SFT + 15 DPO）纯 CPU | **`15.36 s`**（零 GPU 依赖） | 达标 |
| 沙箱死循环拦截与主服务隔离 | `while True: pass`，硬超时 `0.6 s`，`python -I` 隔离 | **`100%` 超时强杀**，临时文件自动清理，主服务零阻塞 | 达标 |
| 全量端到端 API 回归套件 | `pytest` 7 组全链路用例（含 RBAC 与沙箱） | **`7 / 7` 全通过**，总耗时 **`1.06 s`** | 达标 |

## 5.5 本章小结

本章面向多智能体通信拓扑优化算法的工程化落地需求，设计并实现了四层 B/S 架构的 `TopoOpt-MAS` 评测管理平台。平台通过 6 张规范化 SQLite 数据表与 17 个 FastAPI 接口统一纳管多模型底座、可热扩展专家角色库、双范式拓扑推理可视化、轻量级训练与权重发布、子进程隔离代码安全沙箱、隐蔽对抗压测与多维度 Token 成本审计，并通过 7 组端到端自动化测试与毫秒级 CPU 性能压测验证了系统的稳定性与工程实用价值。
