# Figure 7 — Single-Agent 研究演示最终报告（V2.2）

**Parent run:** `FIG7_20261116T182752_dcd5c7ea`
**输入:** `converted_corn_m5.csv` · SHA256 `EE8980888151E276AC9B2F0ABAD606974FC8A3BEEF6C1289E35A44F13BF3BCC0`
**样本:** `CORN_P10` · 700 通道 · 1100–2498 nm · 无标签
**样本范围:** **`RETROSPECTIVE_NOT_INDEPENDENT`**（`in_training_set = false`）

## 1. 研究预览（真实冻结模型推理）

| 项 | 结果 |
|---|---|
| 子运行 | `m5_0ae4d25fedaf4f118b2030173bfadeae` |
| 状态 | `RESEARCH_PREVIEW_UNVALIDATED` |
| **模型输出（source-native）** | **10.11602916** |
| 单位 / 干湿基 / 表示 | **未独立验证** / 用户声明 DRY_BASIS / `UNKNOWN_AS_STORED` |
| OOD | `DEVELOPMENT_DISTRIBUTION_SCREEN_PASS` |

> `10.116029` 为 **source-native model output**；单位与基准未独立验证。

## 2. Critic 审核（模型候选 Critic 研究审核）

来源：**preview 子运行内的 `m5_candidate.review()`**；**不是**独立 Critic Agent。

```json
{
  "accepted": true,
  "issues": [],
  "status": "RESEARCH_REVIEW_ONLY",
  "limitations": "M5 source and representation may be user-declared and unverified. OOD is heuristic; no calibrated uncertainty or formal validation."
}
```

## 3. Single-Agent（真实 Provider）

| 项 | 结果 |
|---|---|
| 子运行 | `single_6d6335cd377a44e7a1eb7358e750cf7f` |
| LLM 状态（该历史运行记录） | **REAL_PROVIDER_CALLED** |
| 推理状态 | **COMPLETE_RESEARCH_CANDIDATE** |
| Provider 调用 | **4 次**（`deepseek-flash`） |
| LLM 决策序列 | candidate → predict → interpret → finish |
| 工具执行 | candidate → predict → interpret → diagnose |

### diagnose 的如实说明

**LLM 从未发出 diagnose 动作**；第 4 个决策是 `finish`。之后由 **`SERVICE_ORCHESTRATION_LAYER`** 代为执行
diagnose（`auto_executed = true`、`after_finish = true`），其完整返回体见 `evidence/diagnosis.json`。

## 4. 调用账目

| 运行 | Provider 调用 |
|---|---|
| 最终成功 Agent | **4** |
| 第一次 ABSTAIN Agent | **4** |
| JSONDecodeError 等失败尝试 | **UNKNOWN**（trace 中无 LLM_CALL 收据，不估算） |

可核对总量下限 **8 次**；
**精确总量不可计算**，不做估算。

## 5. 第一次尝试（保留）

`single_f5d53533b36640d498a87e5796c0fc10` ·
`ABSTAIN` · `REQUIRED_TOOL_EVIDENCE_MISSING`
—— 原样保留，未覆盖、未改写为通过。

## 6. 限制

单位 **UNKNOWN**、干湿基**用户声明**、表示 **UNKNOWN_AS_STORED**；样本 **RETROSPECTIVE_NOT_INDEPENDENT**；
模型为**冻结研究候选**；波段贡献为 **PLSR 关联**而非因果。

## 7. 计数

新增拟合 **0** · 新增 Provider 调用 **0** · 标签读取 **0** · Benchmark/模型资产 **未修改**
