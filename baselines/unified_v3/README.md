# SpecAgent 统一基线套件 v3（5 ML + 5 DL + 5 LLM）

本目录可原样上传到 GPU 服务器，放在仓库根目录下（与 `baseline_outputs_v2/` 同级或其上层均可）。
所有输出写入 `<repo-root>/baseline_outputs_v3_unified/`。

## 1. 服务器上的三步

```bash
cd <repo-root>/specagent_unified_baselines_v3
export TOKENHUB_DEEPSEEK_API_KEY=... TOKENHUB_HY4_API_KEY=... TOKENHUB_MIMO_API_KEY=... \
       TOKENHUB_KIMI_API_KEY=... TOKENHUB_STEP5_API_KEY=...      # 或写入 llm_keys.env（KEY=VALUE，每行一个）

bash run_on_server.sh --check     # ① 探测资产 → manifest_discovered.json；5 个 LLM 各发 1 条冒烟请求
bash run_on_server.sh --stage1    # ② Blocks A–D 全部 ML(多核) + DL(cuda:0)，前台运行（加 --bg 转后台）
bash run_on_server.sh --stage2    # ③ Blocks A–D 的 5 个 LLM 后台并发，实时写 STATUS.txt
bash run_on_server.sh --status    # 查看进度 / 后台进程是否存活
bash run_on_server.sh --pack      # 重建 4 张总表并打包 SpecAgent_Unified_5x3_Baselines_v3.zip
```

Windows 上把 `bash run_on_server.sh` 换成 `pwsh .\run_on_server.ps1`，参数相同。
常用选项：`--repo-root DIR`、`--device cuda:0|cpu|auto`、`--python /path/python`，`--` 之后的参数原样传给
`run_all_benchmarks.py`（例如 `-- --blocks C,D --ml-workers 16`）。

## 2. 文件

| 文件 | 作用 |
|---|---|
| `preprocessing.py` | 固定 `SNV` + 仅在训练行上拟合的 `StandardScaler`（所有 ML/DL 共用） |
| `models_ml.py` | 回归 `PLSR, SVR_RBF, RF, ExtraTrees, Ridge`；分类 `SVM_RBF, KNN, RF, ExtraTrees, PLS_DA`；仅训练集内层 3 折 CV 选参后全训练集重拟合 |
| `models_dl.py` | `CNN1D, Transformer1D, Spectral_MLP, ResNet1D, BiGRU`；回归 MSE / 分类 CrossEntropy；训练集内验证折早停；自动 `cuda:0`/CPU；固定种子 + 确定性算法 |
| `models_llm.py` | 5 个 Direct-LLM 槽位、OpenAI 兼容接口、严格 JSON、并发/退避/断点续传、`LLM_IDENTITY.json`、`llm_quality.csv` |
| `llm_endpoints.yaml` | 5 个槽位的 `base_url / model_id / api_key_env` 及默认参数（不含密钥） |
| `dataset_registry.py` | Block A/B 数据集登记表（文件名模式、目标列、协议）与 Block C/D 冻结资产 |
| `data_loaders.py` | corn.mat、Tecator（csv/arff/npz/StatLib）、表格（csv/xlsx）、Shootout .mat/.zip、Córdoba csv/zip、通用 npz 的读取与外层划分 |
| `blocks_cd.py` | Table 6/7：读取 v2 冻结划分与已有基线、FULL 归档，复刻 v2 的统计（相同权重与 bootstrap 种子） |
| `discover_assets.py` | 第一步：扫描 `--repo-root`，生成 `manifest_discovered.json`，缺失项逐条列出 |
| `run_all_benchmarks.py` | 总控：`--stage ml_dl | llm | report | llm_smoke | all` |
| `pack_results.py` | 打包 4 张总表 + LLM 身份/质量 + `SHA256_MANIFEST.csv`（打包前扫描密钥，发现即中止） |
| `test_smoke_local.py` | 本地自检（合成数据 + 127.0.0.1 模拟 LLM 服务器，不连外网） |

## 3. 统一预处理与防泄漏约定

* ML：每个候选都是 `Pipeline(SNV → StandardScaler → model)`，在每个内层折、以及最终全训练集上**重新拟合**，测试行只做 `transform`。
* DL：早停阶段 scaler 只在内层训练子集上拟合；选定 epoch 后在全训练集重拟合 scaler 与网络（与 v2 相同）。回归目标的均值/方差同样只来自训练行。
* 超参数只用训练集内的 3 折（分组数据用 GroupKFold，分类用 StratifiedKFold）。回归按内层平均 RMSE 选，分类按内层平均 Macro-F1 选，平局取网格靠前者。
* 每个 (block, dataset, case) 的内层折写入 `folds/*_TRAIN_ONLY_INNER_FOLDS.json`。生成的外层划分写入 `splits/<key>.json`，并与数据指纹绑定，续跑时校验。

## 4. 四个实验块

**Block A（Table3A_regression_unified.csv）**：Corn M5 Moisture、Corn MP5 Protein、Corn MP6 Protein、Tecator Fat/Water/Protein、Coffee–Barley、NIR Shootout Assay、Córdoba Wheat Moisture/Protein、Gasoline Octane。
**Block B（Table3B_classification_unified.csv）**：Olives cultivar、Córdoba Grain。

* 外层划分的优先级：找到的冻结划分文件（`**/frozen_splits/<key>.json` 等） > 数据自带官方划分（Coffee/Olives 的 `set` 列、Shootout calibrate+validate/test、Tecator 前 172 / 173–215 行） > 自动生成的 5 折 × 3 次重复（种子 42，分类分层，有组时按组）。来源记录在 `Split_origin` 列。
* 表格列：`Category`（ML/DL/LLM）、`Method`、`Domain`、`Dataset`、`Target`、`Protocol`、`RMSE/MAE/R2`（分类为 `Accuracy/Macro_F1/Balanced_Accuracy`）及其跨重复的 `_sd`、`Valid/Expected/Coverage/Status`。另有 `_wide_RMSE.csv` / `_wide_Macro_F1.csv` 透视表与 `details/*_per_repeat.csv`。
* 数据找不到时，该数据集的 15 行仍会出现，`Status=DATA_NOT_FOUND`，同时写入 `MISSING_ITEMS.csv`。
* 源文件命名与服务器不同时，改 `dataset_registry.py` 里的 `file_patterns`；也可以直接放 `<repo-root>/specagent_v3_inputs/<key>.npz`（数组 `X, y`，可选 `sample_ids, groups, train_mask, test_mask`），它的优先级最高。
* Córdoba Wheat 默认只取 wheat 文件（`cereals=["wheat"]`）；若论文用的是三谷物合并回归，把 `cereals` 改成 `["maize","barley","wheat"]`。

**Block C（Table 6，Tecator 学习曲线 n=20/40/80/120）**：使用 `LC_FROZEN_SAMPLING_PLAN.json` 的 168 个冻结 case（4 规模 × 3 种子 × 14 外层折），并与 `baseline_outputs_v2/table8/TRAIN_ONLY_FOLDS.json` 逐折核对，不一致即停止。没有 plan 时直接用 v2 的 folds 与 predictions 重建。
**Block D（Table 7，Unseen Sorghum，种子 42–51）**：`seed_42..51.json` + `USDA_61815136.xlsx`，76 个开发组 vs 20 个盲测组，内层 GroupKFold(3)；与 v2 的 `TRAIN_ONLY_FOLDS.json` 和 `RUN_IDENTITY.json` 中的划分哈希核对。

合并规则（C/D）：
* v2 已完成的 `PLSR_SNV, SVR_RBF, EXTRA_TREES, CNN1D, SPECTRAL_MLP` 直接复用（`Source=v2 reused`，`Preprocessing` 列如实写 v2 的预处理）；新跑 `RF, Ridge, Transformer1D, ResNet1D, BiGRU`。某个 v2 基线缺失或不完整时自动用 v3 统一预处理补跑。加 `--cd-full-v3` 可额外在 v3 预处理下重跑这 5 个（表中名为 `PLSR[v3]` 等）。
* v2 的 `DIRECT_LLM` 根据 `baseline_outputs_v2/table*/LLM_IDENTITY.json` 的 model 自动映射到对应槽位（例如 DeepSeek_Flash），只补跑另外 4 个 LLM。复用的前提是 v2 的每条预测都有效；若 v2 因 max_tokens=128 等原因出现空答案，该槽位会用 v3 客户端重跑，v2 结果另列为 `DIRECT_LLM_v2`（ML/DL 同理：不完整的 v2 基线不复用）。可用 `--v2-llm-slot <slot|none>` 手动指定；`--cd-rerun-v2-llm` 强制重跑该槽位（v2 结果另列为 `DIRECT_LLM_v2`）。
* `FULL_V2_DIVERSE` 来自 `TECATOR_LC240_FINAL_RESULTS.zip` / `SPECAGENT_UNSEEN_SCHEME_A_FINAL_RESULTS.zip`。没有归档时 FULL 行改取 v2 的 `table8_pooled.csv` / `table11_mean_sd.csv`，此时无法计算配对区间（会记入 MISSING_ITEMS）。
* 统计与 v2 一致：Table 6 按 193 个样本等权汇总，50,000 次配对重采样（rng 2026112999）；Table 7 按种子求 mean ± SD（ddof=1），源组 20,000 次配对 bootstrap（rng 20261130），差值方向均为 FULL − 基线。重采样序列与 v2 相同，所以复用的 v2 基线区间应与 v2 CSV 一致，核对结果写在 `details/table6|7_v2_reproduction_check.csv`。
* 输入文件与 v2 的 SHA256 固定值（npz/plan/xlsx/两个归档）不一致时默认拒绝运行；确认内容等价时可加 `--no-pin-check`。

## 5. LLM 设置与防坑

* 槽位 `DeepSeek_Flash, Hy4_Flash, MiMo_V2_6_Flash, Kimi_K2_6, Step_5_Preview`。默认指向 TokenHub（`https://tokenhub.tencentmaas.com/v1`），模型 ID 与历史跨厂商实验一致；密钥从 `api_key_env` 指定的环境变量读取。覆盖顺序：`LLM_<SLOT>_BASE_URL/_API_KEY/_MODEL_ID` > YAML > `LLM_BASE_URL/LLM_API_KEY`。
* 协议与 v2 DIRECT_LLM 相同：训练集全谱余弦相似度取 top-5，提示里给出 32 个均匀抽取的通道，`temperature=0`，每个测试谱一次请求，无工具。C/D 的提示字节与 v2 完全一致（`.4f`）；A/B 使用 6 位有效数字，分类时提示里给出训练集的类别列表。
* `max_tokens` 默认 1024，小于 512 直接拒绝。若返回 `finish_reason=length` 且 `content` 为空（推理内容耗尽了额度），会自动把 max_tokens 翻倍重发，最高到 `max_tokens_cap`（默认 8192），次数记入 `llm_quality.csv` 的 `max_tokens_escalations`。
* 408/409/425/429/5xx 和网络错误按指数退避 + 抖动重试，并遵守 Retry-After；401/403 只停止该槽位；非法 JSON 最多再请求 2 次。
* 每个查询的终态写入 `llm/<slot>.sqlite`，同时追加到 `llm/<slot>.jsonl`。重启后已有 OK/INVALID 的查询不会重发（`--llm-retry-invalid` 可重试 INVALID）；同一 qkey 的提示或模型变了会报错，防止混用。
* 某个模型拒绝 `temperature=0` 时，冒烟测试会显示 HTTP 400，此时在 YAML 中给该槽位设 `temperature: null`。若想关闭思考，可写 `extra_body: {thinking: {type: disabled}}`。
* A/B 的交叉验证协议默认对全部 3 次重复调用 LLM；想控制费用可用 `-- --llm-max-repeats 1`（LLM 只评估第 1 次重复，表中 `Expected` 会相应减少）。

## 6. 续跑与输出

* `checkpoints/<block>/<dataset>/<method>/<case>.json`：每个拟合完成即原子写入；重跑同一命令只补缺。
* `STATUS.txt`：stage1 / stage2 各自的进度、速率、ETA、最近错误。
* `errors/stage1_errors.jsonl`：失败的拟合（不会中断其他任务，表中显示 `PARTIAL/NOT_RUN`）。
* `MISSING_ITEMS.csv`：找不到的数据、未配置的 LLM、无法复现的 v2 区间等。
* 打包内容：4 张总表（含两份配对检验）、`LLM_IDENTITY.json`、`llm_quality.csv`、`SHA256_MANIFEST.csv`，另附 manifest、MISSING_ITEMS、details 等。

## 7. 本地自检

```bash
python test_smoke_local.py          # 约数分钟；--quick 跳过端到端
```
自检内容：合成光谱上的 5 ML + 5 DL（回归/分类）、CPU 与 CUDA、种子确定性、严格 JSON 解析、YAML 解析、
模拟 LLM 服务器（推理耗尽后的扩额、429 退避、解析重试、401 停止、断点续传不重发、不泄露密钥）、
以及全部读取器格式和 Blocks C/D（使用真实冻结划分 + 伪造的 v2 输出与 FULL 归档）的端到端流程、打包与续跑。
结果写入 `TEST_REPORT_LOCAL.json`。
