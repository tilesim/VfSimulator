# 回归测试与测量证据

本目录保存回归清单、周期基线、精度报告及 CAModel 运行证据。固定输入统一位于 `VFtest/`。

| 路径 | 内容 |
| --- | --- |
| [cases/all_inputs.json](cases/all_inputs.json) | A5 主清单，按输入入口组合下面四份清单 |
| [cases/cce_inputs.json](cases/cce_inputs.json) | CCE 源码：18 个算子与探针、12 个 Softmax、4 个 Membar 用例 |
| [cases/json_inputs.json](cases/json_inputs.json) | 17 个文件入口测试，直接读取 JSON 中的默认参数 |
| [cases/cost_model_regression_cases.json](cases/cost_model_regression_cases.json) | 原有 25 个 Canonical 参数组合与长链用例 |
| [cases/canonical_membar_u1.json](cases/canonical_membar_u1.json) | 34 个 A5 U1 全局阻塞回放，输入与参考值均随仓保存 |
| [cases/baseline_all_inputs.json](cases/baseline_all_inputs.json) | 新版全量 VFSim 周期快照，不是 CAModel 实测值 |
| `cases/baseline_canonical_membar.json` | 原 25 个用例的历史基线，保留用于复查 |
| `cases/archive/` | 历史实验清单及基线 |
| `evidence/cce/` | 对应 CCE 实验的原始日志、输出及二进制证据 |
| `reports/` | 精度与验证结果报告 |
| `docs/` | 回归分析方法 |

输入放在 [VFtest](../VFtest/README.md) 的同名目录中。CCE 经 `load_cce` 解析；
JSON 经 `load_json` 读取；Canonical 在应用清单参数后反序列化为对象，交给
`from_canonical` 校验。后两者使用相同的 Canonical JSON 合同，不是两种 IR。
JSON 中的重复样例只检查文件入口和模型周期，不重复登记精度参考。
指令合同、预期错误和 lowering 预期输出由 tests 单测覆盖，不当作性能样例。

在仓库根目录运行 Python 回归：

```bash
python3 tools/run_cost_model_regression.py --tier smoke
python3 tools/run_cost_model_regression.py --tier full
python3 tools/run_cost_model_regression.py --input-type cce --tier full
python3 tools/run_cost_model_regression.py --input-type json --tier full
python3 tools/run_cost_model_regression.py --input-type canonical --tier full
```

默认不写逐周期日志，结果为 `results/regression_suite/latest/current_metrics.json`
和 `compare_summary.json`。可用 `--out-dir` 分开存放，`--logs` 打开逐例诊断。
本分支是 Python 版。旧版 25 例仍可单独配对运行：

```bash
python3 tools/run_cost_model_regression.py --tier full \
  --suite regression_suite/cases/cost_model_regression_cases.json \
  --baseline regression_suite/cases/baseline_canonical_membar.json
```

只对带 `cce_vf_end` 的用例统计精度，按用例等权计算 1−MAPE；无参考值的
用例仍对比 VFSim 的 `vf_end`。每行是一个输入版本，不等于独立算子数。
历史基线中 GeLU I16、SiLU I64/I96 已有精度超差；新快照不表示这些误差已修复。

新增用例时，在对应目录和清单中登记唯一 ID、`trace` 路径、`tier`，有实测值再登记
`cce_vf_end` 及来源。校验结果后只用 `--tier full --update-baseline` 更新完整快照。
