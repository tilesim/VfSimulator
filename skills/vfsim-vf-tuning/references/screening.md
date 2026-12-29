# VFSim 输入、筛选与诊断

## 构建和单例预测

使用与目标芯片匹配的 C++ VFSim。混合仓 wch/VfSimulator-refactor 从 native/ 构建，纯 C++ 仓 wch/vfsim-cpp-only 从根目录构建。[独立示例](walkthrough.md) 的命令支持两种布局。SIM 指仓库根，BIN 指构建出的 vfsim_native_json_runner。使用绝对路径，runner 默认从构建时的源码树读配置。不要在候选之间改配置或开启理论极限模式。

```bash
git -C "$SIM" rev-parse HEAD
sha256sum "$SIM"/configs/*.json > "$RUN/configs.sha256"
"$BIN" --cce "$BASE" --out-dir "$RUN/trace"
python3 "$SKILL/scripts/diagnose.py" "$RUN/trace"
VFSIM_SCORING_STREAM=1 "$BIN" --cce "$BASE"
```

使用 vfEndCycle 作为包含收尾的预测周期。cyclesExecuted 是引擎执行计数。linearInstCount 不能当成动态指令数。流式模式不传 --out-dir，显式导出走完整路径。若 scoringMode 回退到 eager，记录原因并比较两种路径的结果。使用 trace.json 查看时间线时按 cycle 解释横轴，导出中的 μs 是可视化映射。

## 仓库资料索引

| 问题 | 相对 SIM 的阅读路径 |
|---|---|
| 构建、命令行与 API | README.md、混合仓 native/README.md、docs/input_api.md、VFtest/cce/README.md |
| 指令、资源争用与转发 | docs/instruction_timing.md、docs/execution_resources.md、docs/a5_instruction_coverage.md |
| 派发、循环与寄存器 | docs/execution_model.md、docs/register_model.md、docs/loop_invariants.md |
| 搬运和同步 | docs/lsu_model.md、docs/membar_timing_model.md |
| 精度、日志与回归 | docs/validation.md、docs/configuration.md、docs/README.md |

不同版本可能没有个别文档。以该版本 CLI 的 --help、configs/、api/cce、core/uarch 和回归用例为准。混合仓 C++ 源码路径加 native/ 前缀。

## 生成可比较的输入

- VFSim 原生入口接受含 `__VEC_SCOPE__` 的 CCE，或 Canonical JSON。多函数文件核对 `--cce-kernel` 指定的符号。把动态上下界按实际 case 实例化，保留正确循环层次和尾长。
- TileLang 生成的 `__simd_vf__`、`simd_inst::`、宏和手写内联汇编可能无法直接解析。先保存真实源码。需要代理时只改输入表达，按真实指令保留数据类型、转换、舍入、谓词、UB 别名与字节偏移、post-update、屏障、展开和真实依赖。核对每次调用的指令直方图和循环次数。精确除法展开、量化打包、跨轮状态无法表达时注明缺失。代理只用于预测。
- 将一批可比较的文件放在 `$RUN/search/variants` 的第一层，文件名作为 ID。每个 ID 保留生成参数、原始实现和代理的对应表。一个目录只测同一输入和相同有效工作量。例如比较 4 行与 8 行版本时，先把两次 4 行与一次 8 行归到同一工作量。不同调用数分别仿真，再用完整调用序列实测。不要把两个单 VF 预测值的和当成序列端到端时间。

[筛选命令和结果格式](search.md) 说明了如何批量评分、对照验证和补位。单独使用 screen.py 时还可切换到 Canonical JSON，内置 CAModel 复测只读 CCE。

## 根据证据选下一步

| 观察 | 对照证据 | 优先实验 |
|---|---|---|
| IDU 长时间无法派发 | `idu_resource_blocked.json`、`idu_to_ooo.json`、寄存器活跃区间 | 缩短值寿命，调整展开或交错深度 |
| 队列有指令但执行稀疏 | `start_by_cycle.json`、`done_by_cycle.json`、`trace.json` 的时间间隔 | 分清 RAW forwarding、同一 FU 的 self-II、发射及写回竞争 |
| 展开加大突然变慢 | `vloop_trace.json`、编译后循环体、指令数、重复调用和取指日志 | 在 A5 小循环 32 项缓冲边界两侧取样，复查重取、标量指令、代码布局和 ICache |
| Load/Store 间有长空洞 | `idu_address_blocked.json`、`membar_history.json`、实际地址和访问宽度 | 核查跨轮 RAW、WAR、WAW，验证地址更新、布局和循环切分 |
| 模型快、实际慢 | `model_warnings.json`、`compilerOptimizationStats`、实际汇编与动态日志 | 检查掩码外提、指令重排、额外同步、spill、标量开销和未建模的软件展开 |

以当前版本存在的文件为准。部分 .json 文件按行存一条 JSON。用动态指令实例和循环轮次对齐 trace。区分逻辑值、定义版本、架构寄存器和物理寄存器，源码变量数或模拟器 definition_id 数不能证明无 spill。

[diagnose.py](../scripts/diagnose.py) 读取 start_by_cycle 和 IDU 的两个逐行 JSON 文件。issue_span 是首个到最后一个启动周期的闭区间长度。active_cycles 按端口或访存类别去重，no_start_cycles 只统计所有单元都无新启动的周期。blocked_cycles 对每类原因独立按周期去重，可能与有效执行或其他原因重叠，不能相加当成可节省周期。每项瓶颈都用单因素对照验证。
