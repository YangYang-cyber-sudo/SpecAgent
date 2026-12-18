# Corn 自主科研协作增量 V1

本副本含 Corn Model/Critic Fix V1：单谱跨样本恒定通道数为 null；真实 LLM 的 `rationale` 必须是由 `rationale_contract` 指定的结构化 JSON 字符串，Critic 在执行动作或接受 STOP 前核对字段与理由。失败只在剩余传输额度内反馈重新规划。开发影子模型需显式 `--development-shadow` 及两个哈希固定的可信资产 ZIP；结果仅供 `DEVELOPMENT_ONLY_NONBLIND` 调试，绝不自动注册或作为已审核定量结论。详细安装与验证以包根目录 `DSH_RUNBOOK.md` 为准。

这是安装在现有 SpecAgent release 的 `extensions/autonomous_multi_agent_v1`，不是新的模型引擎或 Web。原有引擎、V3/V4 结果与会话不修改；新任务使用新的 LIVE run。四组均使用现有 Corn 数据绑定、相同 seed、INNER 分折、候选目录、最多 4 个候选和 12 次 INNER fits；需要 LLM 的组最多 3 次传输。比较需要各自独立 run，并在运行前冻结相同数据身份；模式接口不构成已完成的公平对照实验。

| 功能 | 直接复用或本次增量 | 状态 |
|---|---|---|
| 上传、样本/分组与波长、训练折 | `webapp.corn_data`、`intake` | 现有代码；输入声明不能证明仪器或材料身份 |
| 假设、计划、预处理/模型选择、真实训练反馈 | `corn_science.make_request/infer_decision/execute_decision`、原生 Headless 与数值工具 | 现有代码；真实 Headless 在本增量尚未运行 |
| 数据/数值/分组独立检查、反馈 | 本增量 `critic.py` 与 native 收据 | 合成测试；仅训练侧检查，不是独立泛化评价 |
| Oil 波段与文献 | 已验收化学解释 V1 及服务器 round-trip 文件 | 历史开发 INNER 参考；真实实验分数不进入 LLM。轴经过核验时，仅从文献匹配中提供候选及出处，不能当成新样本测量 |
| 定量推理 | `reviewed_corn`、`reviewed_handoff` | 仅已有注册和各项严格审核通过时；当前本地注册表为空，目标可能全部 ABSTAIN |
| 轨迹与报告 | native SQLite、REQUEST/RAW/DECISION/RESULT、增量 JSONL 和报告 | 合成验证；真实新 run 待服务器验收 |
| Web 入口 | 原 Corn 上传页面及 `/api/corn/datasets`；本增量为 CLI | 未增加 Web 按钮；DSH 使用返回的 dataset_id 启动 |

六个角色是工作流中的逻辑职责：LLM 使用原生请求选择假设与合法工具，Preprocessor/Modeler 由该决定映射至原注册工具；Critic 由独立确定性程序复算数值、分折及物理组身份；Orchestrator 传入反馈；Reporter 生成有来源的输出。它不是六个已被分别验证的 LLM，也不声称各角色独立模型。冲突只产生复议选项；该规则不证明因果、化学鉴定或性能优势。原 Headless 保存真实提示、RAW、决策及执行记录；用户提交内容是不可信数据。当前增量拒绝以未审核模型、未知谱轴或历史指标推断新样本含量。

## DSH 安装与执行（科研负责人另行批准后）

1. 在新的独立 SpecAgent release 副本中部署本包 `extensions/autonomous_multi_agent_v1`，保留原 release 和全部 run；不覆盖历史数据。此增量绑定 `RELEASE_BINDING.json` 中 8 个已有接口文件，并继续调用原生 109 文件 `verify_engine()`。若文件不一致或运行环境与原批准配置不一致，STOP，不要改哈希绕过。使用原核准的 Python 3.10.20、既有依赖、Web config 和已验证 Headless transport；不在此包内保存密钥、不新装依赖。
2. 保持当前既有上传入口：`POST /api/corn/datasets` 的 `development_only_confirmed=true`，提供实际来源声明、已知单位及 Corn 宽表；系统自动识别谱列及实际存在的目标。上传成功取得 `dataset_id`。不要把最终测试或 holdout 标签放入上传文件；单谱无标签无须填写目标。未经核验的仪器/波长/表示继续是 UNKNOWN。
3. 在新 release 根目录运行：

```powershell
$py = '<服务器原批准 Python 3.10.20 完整路径>'
$config = '<原审核 Web config 完整路径>'
& $py -X utf8 -B -s -m unittest -v extensions.autonomous_multi_agent_v1.test_workflow
# 审核另行授权后：只读诊断 + 原生 LLM，不启动训练
& $py -X utf8 -B -s -m extensions.autonomous_multi_agent_v1 --dataset-id <上传后的dataset_id> --config $config --mode FULL_SPECAGENT --attest-development-only --confirm-new-live-run
# 仅当上传参考标签、分组和来源均合法且科研负责人批准拟合时，新增 --allow-supervised-fits
```

`--allow-supervised-fits` 不会绕过原入组、分折、候选、轴和预算检查。它不授权 final refit、外层评分或使用留出标签。没有标签或没有此参数时，工具菜单移除 TEST；真实模型推理仍须原有审查及输入适用性检查通过。任务会生成新 run_id；相同样本上的另外三种协议使用 `--mode CLASSICAL`、`PROMPT_ONLY`、`TOOL_ASSISTED`，每次新 run，实际预算分别记录。`PROMPT_ONLY` 不调用训练工具；`TOOL_ASSISTED` 使用原研究反馈但不注入本增量的独立 Critic；`FULL_SPECAGENT` 在下一次原生真实 LLM 请求中注入独立数值反馈；`CLASSICAL` 为原固定规则、0 LLM。

输出位于原 `engine/web_data/runs/<run_id>/`：`MULTI_AGENT_REPORT.json/.md`、`MULTI_AGENT_TRACE.jsonl`、原 `REPORT`、`events.sqlite`、`science/requests/turn_*/REQUEST.json`、`HEADLESS/RAW.json`（若真实返回）、`DECISION.json`、`RESULT.json`、训练收据与 `multi_agent_figures/`。上传光谱和 INNER 散点有明确来源；历史 Oil 化学图只读列作参考。模型、单位、分布、文献或物理样本身份不足时明确 UNKNOWN/ABSTAIN。LLM 供应商 token 和费用不可核实时记 UNKNOWN。

未知中断、RAW 不合法、收据错误、哈希漂移、无效折或配置失败均 BLOCKED，不自动重试、不释放未知开销；保留原生文件和账本，由负责人核查。`MULTI_AGENT.lock` 或 `WORKER.lock` 未知残留不得自行删除。本增量不提供自动断点续跑；暂停或中断后需单独检查原生会话，再由负责人决定，不得用新 run 假装延续。不要把 `COMPLETE` 的报告状态解释为模型已通过独立外部验证。

## 本地测试边界

`test_workflow.py` 的 Headless 响应是合成 mock；合成端到端例子使用 3 次真实 Python estimator fits，但输入是生成的合成矩阵。其余模拟无标签路径不拟合。没有进行新的真实数据拟合、真实 LLM 调用或 holdout 评测；`example/SYNTHETIC_TRACE.json` 同样只是合成接口示例。服务器 Headless 和经审批模型的最终端到端表现尚未验证。
