# INV_PLSR秩一致性：独立release，最多3次真实INNER复核

不覆盖旧V2.8.3，不重跑K24，不调用LLM，不读取outer query、评分或holdout，不修改原始收据/模型。继续使用服务器已批准的Python与隔离边界，无需新依赖。

```powershell
$ErrorActionPreference='Stop'
$r='C:\Yang\光谱\SpecAgent\extensions\autonomous_study_v2_8_3_rank_consistency_v1'
$old='C:\Yang\光谱\SpecAgent\extensions\autonomous_study_v2_8_3_search_v1'
$py='C:\Yang\光谱\SpecAgent\envs\specagent_round1_env_v1\python.exe'
if ((Get-FileHash -LiteralPath $py -Algorithm SHA256).Hash -ne '3D456D297B702CEDFABA9E566885AC9CFB8A94AD652B24713C186D452BC8B242') { throw 'INTERPRETER_DRIFT' }
Set-Location -LiteralPath $r
& $py -B -s verify_release.py
if ($LASTEXITCODE) { throw 'SOURCE_STOP' }
& $py -X utf8 -B -s tests/test_inv_rank.py --out "$r\runs\rank_tests_server_001"
if ($LASTEXITCODE) { throw 'TEST_STOP' }
```

测试只拟合人工数据，不把其分数当真实Melamine结果。新目录若已存在使用新测试后缀，保留失败记录。不要改变权限或扩大allowlist。

## 训练侧复核

科研负责人审核补丁后，只复核f0原来已经选中的INV_PLSR（candidate_014）；脚本从原生selection seal确定候选，不能人工指定新参数。原料为已绑定的f0训练包，不读取全配方pickle。包内`input_examples`是另一个f1示例，**不要用它替代当前f0**。

```powershell
$cfg="$old\runs\mel_f0_comb_002\RUN_CONFIG.json"
$sha=(Get-FileHash -LiteralPath $cfg -Algorithm SHA256).Hash
# 只读预检：0 fits，不加载训练数组；独占新输出。
& $py -X utf8 -B -s tools/validate_inv_rank.py --old-config $cfg --old-sha $sha --old-release $old --out "$r\runs\rank_plan_001"
if ($LASTEXITCODE) { throw 'IDENTITY_STOP' }
# 明确执行：原候选、原inner3，最多3 fits；无搜索、无refit、无outer评分。
& $py -X utf8 -B -s tools/validate_inv_rank.py --old-config $cfg --old-sha $sha --old-release $old --out "$r\runs\rank_validation_001" --execute-inner
if ($LASTEXITCODE) { throw 'VALIDATION_STOP_KEEP_ALL_OUTPUT_NO_AUTOMATIC_RETRY' }
```

配置或目录若与现存原生路径不同，用真实已批准路径及实际SHA；不得猜数据身份。若服务器`v24_models.py`并非本版核对的原V2.8.3字节，脚本返回`SERVER_MODEL_SOURCE_DIFFERS_RETURN_SOURCE_NO_GUESSING`，回传源码后STOP，不覆盖服务器修改。已完成的历史候选不重训；本次3次是独立标记的正确性验证成本，不记为原Agent的新决策或新搜索收益。

期望`RANK_VALIDATION_RESULT.json`：有效inner rank均1；修复前后INNER指标、逐recipe稳定性应一致到数值误差，配对预测最大差≤1e-9；3次INNER、0 LLM、0 FINAL_REFIT、0 outer/holdout。若不满足，保留所有计费和失败日志并STOP，不调整rank、阈值或参数追分。脚本不会以缺失结果代替零，也不会断点后偷偷重训；输出存在时拒绝执行。

真实部署rank1由本地生产接口人工数据测试覆盖；本次真实验证脚本不执行部署或R862重测。未来已冻结的新研究会话使用本release后，会自动将同一协议rank用于inner和refit，并在deployment seal记录validated/deployed rank。不得在新release强行恢复旧source_identity会话；不把旧rank2模型截断后直接冒充新refit。Headless、BO、checkpoint等入口原样保留，无需为本任务调用。

回传`RANK_VALIDATION_RESULT.json`、`RANK_VALIDATION_IDENTITY.json`、3条fit账本/完整操作日志及candidate_000的OOF/recipe证据即可；不回传外层标签。复核完成后STOP，冻结方法，等待负责人安排泛化评价。
