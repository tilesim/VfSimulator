# 执行模型

`core/simulator.*::CoreVfCostModel` 接收经过 API 校验的 `CanonicalVfInfo`，应用 VF 配置覆盖，调用 `prepareProgram()` 并创建 `Engine`。Engine 按 cycle 推进组件，直到指令流、传输、执行状态及屏障排空。

## 程序准备

`execution/prepare.*` 检查执行能力并准备内部 value 表。`execution/expansion.*` 展开循环，构造 `DynamicInst`，解析动态定义身份、最后使用信息及循环边界。静态布局数量 `linearInstCount` 包含循环首尾控制条目。

`Registers::rename()` 为动态指令绑定物理源和目的，生成共享的 `Uop`。Uop 引用本次运行 ParamDB 持有的只读 `InstructionProfile`，并保存状态、时间和访存/对齐依赖。ParamDB 的生命周期覆盖组件运行及结果写出。

## 组件流转

```mermaid
flowchart LR
    IFU -->|指令供给| IDU
    IDU -->|派发进度| IFU
    IDU -->|传输与重命名| SHQ
    IDU -->|传输与重命名| LSU
    SHQ --> OoO --> EXQ --> EXU
    Registers -->|信用| IDU
    Registers -->|数据就绪| OoO
    Registers -->|数据与对齐就绪| LSU
    LoopControl -->|循环开放| IDU
    Membar -->|访存门控| LSU
```

IFU 提供指令流并跟踪循环供给时刻。IDU 按序分派，检查循环开放、取指就绪、分派宽度、寄存器和队列信用及地址状态。Engine 为传输中的指令预留资源，到达后完成重命名与入队。

IDU 按操作数位置判断微操作拆分。至少三个向量寄存器源、至少三个谓词寄存器源、
或合计至少两个向量及谓词寄存器目的，满足任一条件就拆分。重复读取同一寄存器按
多个位置计算。例如 `VMULA` 的累加器也作为源，`PAND` 的三个谓词源计入同一类。
普通 `VADD` 的两个向量源与一个谓词掩码分开计数。标量与 UB 地址不占寄存器源位置。

拆分指令占两个 IDU 派发位置，成功派发后结束本周期的派发。默认宽度为 5 时，
前三条普通指令后可继续派发一条拆分指令，前四条后则需等到下一周期。
单宽配置允许拆分指令独占一拍，理论极限模式跳过此限制。
拆分只影响 IDU，循环缓冲、后端队列和执行单元仍按一条指令处理。

COMPUTE 进入 SHQ；OoO 根据就绪状态、合法端口、FU 策略和 EXQ 容量选择指令。EXQ 维护每端口的 FU 队列；EXU 检查端口、II 和在执行容量，发布开始并在 latency 到期时完成。直接发射场景使用 SHQ→EXU 路径。

LOAD/STORE 进入 LSU，受依赖、屏障、端口和共享 UB 预算约束。STORE 同时占用 SHQ 共用信用。各组件持有自己的队列与状态，Engine 组织跨组件时序。

## 周期阶段与控制

单周期依次处理可见信用、传输接收、IDU 填充、屏障更新和有序分派；随后处理源/SHQ 信用释放、执行完成和依赖就绪，再进行 LSU、OoO 和 EXU 仲裁。LSU 两轮仲裁共享当周期的端口、事务槽和字节预算。

`execution/loop_control.*` 记录 VLOOP 起点、body 开放时间、迭代步距与分派反馈。展开后的指令保留迭代身份，循环控制器在运行时施加开放门槛。最内层 unroll 按 load/compute/store 分组；不支持的展开形式由执行准备拒绝。

`execution/membar.*` 根据动态指令顺序管理屏障，向 LSU 提供访问门控。尾部屏障退休参与 VF 排空。

`cyclesExecuted` 为执行排空周期，`vfEndCycle` 为最后完成或屏障退休周期加 ISA drain cost。达到周期上限仍未排空时抛出异常。

## 循环缓冲与重取

A5 的循环缓冲可驻留 32 条指令。IDU 每成功派发一条指令，`IFU::onDispatch()` 就更新本轮计数和派发时间。遇到同一最内层循环的下一轮首条指令时，`IFU::canSupply()` 根据上一轮长度判断能否直接回卷。等待重取期间，已派发的指令继续在后端执行。

对超出容量的循环，设上一轮首条指令派发于周期 t，共派发 N 条，IDU 每周期最多派发 B 条。末尾 W 条指令的派发可与重取重叠，前缀长度 P = max(0, N − W)。

- 前缀耗时从本轮首条指令派发算到第 P 条派发，包含首尾周期。P 为 0 时耗时为 0。
- 前缀额外等待为 max(0, 前缀耗时 − ceil(P/B))。
- 下一轮最早供给周期为 t + ceil(N/B) + 重取延迟 + 前缀额外等待。实际派发还需满足循环控制、地址和资源约束。

例如，40 条指令每轮按 5 条每周期派发，最后 12 条可与重取重叠。前 28 条用时 6 个周期时，两轮首条指令的派发间隔至少为 8 + 7 = 15 个周期。前 28 条若用时 10 个周期，最小间隔增至 19 个周期。

计数依据是循环外提和展开后实际经过 IDU 的指令。独立处理的屏障和输入中未表达的编译器标量指令均不计入 N。大量额外标量地址计算可能导致预测偏快。跨外层迭代、跨顶层块及理论极限模式跳过重取等待。参数见[配置说明](configuration.md#a5-循环缓冲与重取)。

## EXU 时序约束

每个 EXU 按 opcode/form 保存 self-II 的下一次允许发射周期。
候选指令 A 同时检查上一次 A 的 self-II，以及该端口最近已发射指令 B 的转换 II：

```text
earliest(A) = max(last_issue(A) + II(A,A), last_issue(B) + II(B,A))
```

中间插入其他指令后，A 的 self-II 截止周期继续有效。每端口每周期最多接收一条计算
指令，默认最多 7 条在途指令。EXQ 预测考虑历史 self-II、队列内同 opcode/form
指令和队尾转换间隔；EXU 实际发射再次检查状态。

EXU 发射时预留 `issue_cycle + latency` 对应的完成周期。
同一 EXU 每周期最多完成一条计算指令；冲突时推迟候选指令发射，直到完成周期空闲。
ALU、SFU 和谓词计算共享所在 EXU 的完成带宽，两个 EXU 独立维护预留。
LSU 使用独立的访存完成规则。指令 latency 和 forwarding 参数保持其配置值。
