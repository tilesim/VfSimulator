# VFSim 输入、筛选与诊断

## 选择入口

优先查用户指定的 VFSim 工作树，A5 参考分支为 `wch/vfsim-cpp-only`。核实本地 commit 与实际 runner。若用户要求远端最新版，在权限允许时核对远端提交后用隔离工作树构建。为不同版本分开构建目录，C++ runner 会读取构建时指向的源码树配置。

下文的 `SKILL` 指本技能目录，`SIM` 指纯 C++ 工作树，`RUN` 指新的实验目录，均用绝对路径。已有可用 runner 时省略构建。

```bash
git -C "$SIM" rev-parse HEAD
cmake -S "$SIM" -B "$RUN/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$RUN/build" --target vfsim_native_json_runner -j 2
BIN="$RUN/build/vfsim_native_json_runner"
"$BIN" --help
"$BIN" --cce "$SIM/VFtest/cce/pset_vadd_single.cce" --out-dir "$RUN/smoke"
```

记录配置哈希、版本、原始输入及循环实参。切换到混合仓时先看实际 CMake 入口和 CLI 帮助。Python 分支仅在用户接受时使用，运行 `python3 main.py --help` 检查参数。禁用理论极限模式做正式排序。

## 生成可比较的输入

- VFSim 原生入口接受含 `__VEC_SCOPE__` 的 CCE，或 Canonical JSON。多函数文件核对 `--cce-kernel` 指定的符号。把动态上下界按实际 case 实例化，保留正确循环层次和尾长。
- TileLang 生成的 `__simd_vf__`、`simd_inst::`、宏和手写内联汇编可能无法直接解析。先保存真实源码。需要代理时只改输入表达，按真实指令保留数据类型、转换、舍入、谓词、UB 别名与字节偏移、post-update、屏障、展开和真实依赖。核对每次调用的指令直方图和循环次数。精确除法展开、量化打包、跨轮状态无法表达时注明缺失。代理只用于预测。
- 将一批可比较的文件放在 `$RUN/variants` 的第一层，文件名作为 ID。每个 ID 保留生成参数、原始实现和代理的对应表。一个目录只测同一输入和相同有效工作量。例如比较 4 行与 8 行版本时，先把两次 4 行与一次 8 行归到同一工作量。不同调用数分别仿真，再用完整调用序列实测。不要把两个单 VF 预测值的和当成序列端到端时间。

```bash
python3 "$SKILL/scripts/screen.py" --runner "$BIN" \
  --baseline "$RUN/base.cce" --candidates "$RUN/variants" \
  --top 10 --out "$RUN/round01"
```

- 基线是 `.json` 时自动选择 `--trace`。所有 CCE 共享同一 VF 名时可加 `--kernel NAME`。每轮新建输出目录，脚本拒绝覆盖。脚本按文件内容去重，无法判定数学等价、寄存器溢出或机器码是否相同。
- 启用 `VFSIM_SCORING_STREAM=1` 时不传输出参数。对基线和入围项用显式 `--out-dir` 重跑，检查 `vfEndCycle` 和 `linearInstCount`。旧 runner 不支持流式评分或需逐项检查告警时用 `--full`。大规模搜索注意 trace 磁盘用量。
- `scores.csv` 保留所有记录，`shortlist.csv` 首行为基线，后面按包含 drain 的 `vfEndCycle` 升序。正的 `predicted_drop_pct` 表示预测耗时降低。进入前十仍可能比基线慢。检查 failed、review、unchecked 以及基线诊断。参数回退有机会扭曲名次，不能拿缺失记录当零周期。trace 路径相对于当轮目录。

## 根据证据选下一步

| 观察 | 对照证据 | 优先实验 |
|---|---|---|
| IDU 长时间无法派发 | `idu_resource_blocked.json`、`idu_to_ooo.json`、寄存器活跃区间 | 缩短值寿命，调整展开或交错深度 |
| 队列有指令但执行稀疏 | `start_by_cycle.json`、`done_by_cycle.json`、`trace.json` 的时间间隔 | 分清 RAW forwarding、同一 FU 的 self-II、发射及写回竞争 |
| 展开加大突然变慢 | `vloop_trace.json`、编译后循环体、指令数、重复调用和取指日志 | 在 A5 小循环 32 项缓冲边界两侧取样，复查重取、标量指令、代码布局和 ICache |
| Load/Store 间有长空洞 | `idu_address_blocked.json`、`membar_history.json`、实际地址和访问宽度 | 核查跨轮 RAW、WAR、WAW，验证地址更新、布局和循环切分 |
| 模型快、实际慢 | `model_warnings.json`、`compilerOptimizationStats`、实际汇编与动态日志 | 检查掩码外提、指令重排、额外同步、spill、标量开销和未建模的软件展开 |

以当前版本存在的文件为准。部分 .json 文件按行存一条 JSON。用动态指令实例和循环轮次对齐 trace。区分逻辑值、定义版本、架构寄存器和物理寄存器，源码变量数或模拟器 definition_id 数不能证明无 spill。

## 最小可跑的筛选示例

从上述 C++ 工作树取向量加法样例，交换互相独立的两次加载以演示完整评分流程。用新目录运行。这个例子只检验工具链，两版预测相同也合理。

```bash
mkdir -p "$RUN/add/variants"
cp "$SIM/VFtest/cce/pset_vadd_single.cce" "$RUN/add/base.cce"
python3 - "$RUN/add" <<'PY'
from pathlib import Path
import sys
folder = Path(sys.argv[1])
lines = (folder / "base.cce").read_text().splitlines(keepends=True)
i, j = [k for k, line in enumerate(lines) if line.lstrip().startswith("vlds(")]
assert j == i + 1 and "va, a," in lines[i] and "vb, b," in lines[j]
lines[i], lines[j] = lines[j], lines[i]
(folder / "variants/reversed.cce").write_text("".join(lines))
PY
python3 "$SKILL/scripts/screen.py" --runner "$BIN" \
  --baseline "$RUN/add/base.cce" --candidates "$RUN/add/variants" \
  --out "$RUN/add/score"
```
