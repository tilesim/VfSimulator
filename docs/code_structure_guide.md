# C++ 微架构仿真器

C++17 实现使用 CanonicalVfInfo 描述程序，并逐 cycle 推进微架构组件。
`api/input_api.h` 提供输入接收接口，`core/simulator.h` 提供周期预测接口。
Canonical JSON、指令 Catalog、参数配置和测试输入随仓库提供。

## 输入与调用

`InputAPI::loadJson(path)` 解码并校验 Canonical JSON v1/v2。
`InputAPI::fromCanonical(vf)` 校验直接构造的 CanonicalVfInfo，返回接收成功的对象。
两种输入在 API 出口完成通用语义校验。
`CoreVfCostModel` 构造时加载参数快照，`runVfInfo()` 接收校验成功的对象，
合并 VF 配置覆盖、准备指令并运行仿真。
`InputAPI::loadCce(path, kernelName, loopParams)` 解析 CCE，`newBuilder()` 返回显式构造工具。
`api/cce/` 负责源文件扫描、Catalog 调用绑定、软件展开、规范化、仿射表达式及值版本化；
`api/programmatic/` 负责 Builder 注册和循环作用域。
`api/json/serialization.*` 提供 `decodeCanonicalVfInfoJson()` 与 `encodeCanonicalVfInfoJson()`。

```cpp
#include "api/input_api.h"
#include "core/simulator.h"

const auto vf = vfsim::InputAPI::loadJson("program.json");
vfsim::CoreVfCostModel simulator("/path/to/VfSimulator", "/tmp/vfsim-result");
const auto result = simulator.runVfInfo(vf);
const auto cycles = result.vfEndCycle;
```

Core 的执行准备检查控制指令、循环展开等执行能力，并构造内部指令和值信息。
存储类别由 CanonicalValue 的 storage 字段确定。
`canonical_dynamic_instruction_limit` 默认限制展开后的指令数量为 20,000；
值为 0 时关闭限制，适用于显式控制规模的回归程序。

## 目录职责

```text
VfSimulator/
  CMakeLists.txt
  api/
    input_api.h/.cpp
    cce/             CCE 解析、CANN 软件展开、规范化与定义版本化
    programmatic/    Canonical Builder 与循环作用域
    common/          Canonical、Catalog、诊断与校验
    json/            JSON 解析与 Canonical 编解码
    generated/       编译进库的指令和配置字段数据表
  core/
    simulator.h/.cpp
    execution/       指令准备、展开、Engine、loop 与 membar
    uarch/           硬件组件与状态转换
    params/          参数快照、Profile、时序查询与回退
    trace/           事件记录、结果写出与 Perfetto 导出
  cli/               命令行入口
  tests/             C++ 组件与契约测试
  VFtest/            CCE、Canonical 和 JSON 固定输入
  configs/           语义、软件展开与微架构参数
```


| 目录或文件 | 功能 |
| --- | --- |
| `core/simulator.h/.cpp` | 公共仿真接口、配置组合和结果返回 |
| `core/execution/instruction.h` | 动态指令、重命名后的 Uop 和内部 value 信息 |
| `core/execution/prepare.*` | 执行能力检查、内部 value 表准备 |
| `core/execution/expansion.*` | 循环展开、动态定义身份、末次使用和循环边界标注 |
| `core/execution/engine.*` | 全局 cycle、传输延迟、分派预算、组件协作和排空 |
| `core/execution/loop_control.*` | VLOOP 启动、循环反馈与分派开放时间 |
| `core/execution/membar.*` | 屏障接收、同步释放、消费者门控和控制完成 |
| `core/uarch/ifu.*` | 提供指令流，根据 IDU 派发进度计算循环重取时刻 |
| `core/uarch/idu.*` | 有序分派、资源预算和地址更新依赖 |
| `core/uarch/register_bank.h`、`core/uarch/registers.*` | 物理寄存器、重命名、源释放、可见信用和对齐状态 |
| `core/uarch/shq.h` | 计算等待队列及共享 SHQ 信用 |
| `core/uarch/ooo.*` | 就绪指令选择、SHQ 到 EXQ 的端口分配和直接发射 |
| `core/uarch/exq.*` | 各端口的资源队列、共享容量、接收时间和队首选择 |
| `core/uarch/exu.*` | EXU 端口、子单元接收时间、例外 II、运行中指令和完成 bank |
| `core/uarch/lsu.*` | LSQ、访存依赖、load/store 优先级及共享 UB 预算 |
| `core/params/` | 参数类型、文件读取、配置解析、指令查询和缺失项回退 |
| `core/trace/` | 事件快照、结果类型、日志及 Perfetto Trace 写出 |
| `cli/` | CCE / Canonical JSON 命令行工具 |
| `tests/` | 输入契约、组件时序、资源、地址、谓词和 membar 测试 |

组件持有各自的队列和运行状态；Engine 管理组件之间的时序。
SHQ、EXQ、EXU、LSU 和完成跟踪共用同一 Uop 对象。
Engine 的活跃指令集合用于完成检查与排空。
Uop 引用本次运行的 ParamDB 持有的只读 InstructionProfile；指令类别、latency、FU 和
允许端口由 Profile 提供。ParamDB 的生命周期覆盖 Engine、各组件和 Trace 写出。

`api/common/validator.*` 校验定义、作用域、循环、访存和依赖；
`api/common/instruction_validation.*` 校验 Catalog 的指令形式和操作数。
`core/trace/recorder.*` 记录事件，`writer.*` 写出结果和事件文件，
`perfetto.*` 将事件导出为 Perfetto JSON。

`api/common/` 定义语义类型、Catalog、诊断和校验；
`api/json/` 负责 JSON 解析及 Canonical 解码；
`api/generated/` 存放编译进库的数据表，与 `configs/instruction_catalog.json`、
`configs/cce_lowering.json` 及 `configs/uarch_override_schema.json` 配套维护。
普通构建直接使用这些数据表。

## 周期推进

每个 cycle 依次更新可见信用、接收传输中的指令、补充 IDU、更新屏障并执行有序分派。
后端随后处理源与 SHQ 信用释放、执行完成、就绪状态、LSU 发射和 OoO 发射。
LSU 的两次发射阶段共享当周期的端口、事务槽和字节预算。
执行完成与屏障完成共同决定 VF 排空时间，ISA 的 drain cost 加入 vfEndCycle。

## 构建与验证

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVFSIM_BUILD_TESTS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
build/vfsim_native_json_runner \
  --trace VFtest/canonical/fixtures/v1_valid_loop.json \
  --out-dir /tmp/vfsim-native
```

库目标为 `vfsim::native_core`，可通过 `add_subdirectory(/path/to/VfSimulator vfsim-build)` 引入。
JSON runner 独立于测试开关构建。`--max-cycles` 可覆盖程序的周期上限。
参数文件从 baseDir 下的 configs/ 读取；环境变量路径选择见[参数配置](configuration.md)。
同一模型的连续运行共享只读 `ParamBundle`，配置文件和路径环境变量的更新在创建
新的模型实例后生效。每次运行创建独立的 `ParamDB`、查询缓存、警告和微架构状态。
forwarding 按 producer opcode/form 与 consumer opcode/form 缓存相对周期数。

结果包括 cyclesExecuted、vfEndCycle、linearInstCount、resultsDir 和 tracePath。
linearInstCount 统计静态线性布局条目，包含循环首尾控制条目。
输出目录包含 sim_history.json、start_by_cycle.json、done_by_cycle.json、
idu_to_ooo.json、地址与资源阻塞日志、vloop_trace.json 和 trace.json。
启用 membar timing 时输出 membar_history.json；发生参数回退时输出 model_warnings.json。
开始和完成事件使用静态指令 ID、迭代路径和 stream_seq 关联到 Canonical 程序。

日志中的 `src/dst` 使用 Canonical 定义身份；`src_value_instances/dst_value_instances`
记录定义及其动态迭代路径。每个迭代项包含 loop ID、iteration、induction variable 和 induction value。
Perfetto 输出进程及线程元数据、真实开始/完成区间和对应的 Canonical 身份。
警告记录保留数字、字符串及嵌套对象类型。

`core/uarch/sub_exu.h` 按 self-II 维护单个子单元接收周期；`core/params/resources.h/.cpp` 定义资源时序公式及参数校验。
