# 从空目录跑通一次优化

有可用且获准使用的目标卡时，可按 [真机流程](npu.md) 连接工程测试程序，在下文第 2、4 步把 --cann 和工具链路径换成 --npu-runner 和实卡测试程序路径。第 3 步筛选方式不变。

下面的 CAModel 练习不需要业务代码、历史归档、实卡或其他 Skill。使用 Linux Bash、Python 3.9+、CMake 3.20+、C++17 编译器以及带 A5 CAModel 的 CANN。未安装 CANN 时只可运行生成与预测部分。先看 [环境检查](camodel.md)。路径使用绝对路径，所有命令在同一个 Shell 运行。

## 1. 准备

在 VFSim 仓库根目录打开 Bash。若 Skill 单独解压，修改 SKILL。CANN 指向包含 bin 和 tools 的工具链根目录，按本机情况设置。建议使用本机 Linux 文件系统，保证临时空间充足。每次实验开新目录。

```bash
set -e -o pipefail
export SIM="$PWD"
export SKILL="$SIM/skills/vfsim-vf-tuning"
export CANN="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
export RUN="$(mktemp -d "${TMPDIR:-/tmp}/vf-tune.XXXXXXXX")"
export PYTHONDONTWRITEBYTECODE=1
echo "$RUN"
sha256sum "$SIM"/configs/*.json > "$RUN/configs.sha256"
S="$SKILL/scripts"
SRC="$SIM"
if test -f "$SIM/native/CMakeLists.txt"; then SRC="$SIM/native"; fi
cmake -S "$SRC" -B "$RUN/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$RUN/build" --target vfsim_native_json_runner -j 2
BIN="$RUN/build/vfsim_native_json_runner"
"$BIN" --help
python3 "$S/demo.py" "$RUN/case"
CASE="$RUN/case/case.json"
BASE="$RUN/case/base.cce"
```

示例对 4096 个 FP32 数计算 `x³+x`，每轮 4 组，每组 64 个元素，共 16 轮。输入为可精确表示的小整数乘 1/8。CPU 生成独立参考和初始全 0xff 的输出，既检查结果也检查只读输入。输入和输出各占 16 KiB UB。示例关闭 CCEC 向量重排以观察手排效果，生产任务沿用工程选项。

## 2. 先校验再分析

```bash
python3 "$S/tune.py" baseline --case "$CASE" --source "$BASE" \
  --runner "$BIN" --cann "$CANN" --out "$RUN/check" --max-error-pct 10
cat "$RUN/check/diagnosis.json" "$RUN/check/base/measurement.json"
```

检查两侧 VMUL 128 次、VADD 64 次、读写各 64 次、PSET 一次。CAModel 可能另有地址和结束指令。VFSim 的 linearInstCount 包含静态控制信息，不能直接与动态次数相比。结合寄存器阻塞和两条 EXU 的使用情况，试验交错四条独立运算链能否减少发射空洞。若误差或告警检查失败，先看 [排错](camodel.md)，不要跳过基线。

## 3. 批量生成和筛选

```bash
python3 "$S/generate.py" "$RUN/case/dag.json" "$RUN/search" --count 1000 --seed 7
cmp "$BASE" "$RUN/search/base.cce"
c++ -O2 -std=c++17 -I"$SIM" "$S/batch.cpp" \
  "$RUN/build/libvfsim_native_core.a" -o "$RUN/batch"
python3 "$S/screen.py" --runner "$BIN" --gate "$RUN/check/baseline.json" \
  --baseline "$BASE" --candidates "$RUN/search/variants" --top 10 \
  --batch "$RUN/batch" --sim "$SIM" --out "$RUN/ranking"
cat "$RUN/ranking/shortlist.csv"
```

批量助手适配两种仓库布局。使用现成 runner 或没有静态库时，跳过 c++ 命令并同时移除 --batch、--sim。此时逐文件调用 CLI。小规模先试 --count 20，大规模可用 --count 10000。运行前查看 [依赖约束与筛选规则](search.md)。

## 4. 复测与交付

```bash
sha256sum -c "$RUN/configs.sha256"
python3 "$S/tune.py" final --cann "$CANN" --case "$CASE" \
  --baseline "$RUN/check" --ranking "$RUN/ranking" --out "$RUN/final"
cat "$RUN/final/results.json" "$RUN/final/summary.json"
```

每名候选单独编译和运行。summary.json 给出包含原版在内的周期最小值，provisional.cce 是待验收实现。复查资源、并列项和多次测量稳定性。机器码去重和回写按 [搜索与复测](search.md) 执行。所有轮次保留独立目录。

## 替换为自己的算子

1. 用 [等效 CCE](lowering.md) 替换 BASE。用真实 ABI、输入和独立 golden 创建 [case.json](camodel.md)。基线时选择一组真实循环参数。
2. 将需要调度的连续区域写成 [dag.json](search.md)，保证原顺序还原为 BASE。涉及算法变换时用单独生成器输出等工作量的 .cce 目录，后续工具相同。
3. 换 shape 时新建 RUN 或独立子目录。使用相同候选 ID 对齐不同 shape。带标量 ABI、多核、多 VF 或容差校验的任务走工程 Host；保留相同的基线、预测、Top 10 和回写检查。

## 一次实际运行的核对值

在 A5 Ascend950PR_9599、CANN 9.0.0、VFSim 混合仓 d3d2297 的 C++ 实现上，使用上述样例、种子 7 和 1000 个候选。下表给出一次复测的结果，供检查量级和诊断方法。更换版本或调度选项可能改变数字。

| 项目 | VFSim | CAModel |
|---|---:|---:|
| 原始 VF | 167 cycle | 171 cycle |
| 入围的 10 个 VF | 均为 165 cycle | 167～169 cycle |
| v000027 | 165 cycle | 167 cycle |

基线预测低估 2.34%。37 个候选并列预测第一，取稳定排序的前 10 个，全部通过逐字节校验，4 个并列实测最快。v000027 的 64 次加载从 64 个启动周期集中到 38 个，vector_credit 阻塞从 76 个周期降到 62 个，发射跨度只从 124 收缩至 122。两条 EXU 的活跃周期保持 97 和 96。阻塞与计算存在重叠，不能把 14 个阻塞周期全部计作收益。最后按实测计算独立 VF 耗时降幅为 4/171，即 2.34%。该示例未测融合算子。
