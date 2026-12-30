# Python 执行模型

`CoreVfCostModel.run_vf_info()` 接收通过 API 校验的 Canonical 程序，解析参数、准备
动态指令并创建 `Engine`。Engine 按 cycle 更新各组件，直到指令流、传输和执行状态排空。

## 程序准备

`hoist_loop_invariants()` 在 Canonical 层按纯度、标量和循环反馈依赖进行[循环外提](loop_invariants.md)，保留静态身份与出口绑定。
`prepare_layout()` 调用 `CoreLoweringPass.lower()`，直接从 Canonical 节点生成
扁平静态指令序列、值声明和顶层循环边界，不再构造嵌套的字典程序。
`ValueStorageLookup` 根据显式声明查询存储类别。
普通模式由 `expand_program()` 调用 `DynamicExpander`，根据 count/unroll 生成
`DynamicInstruction`，解析动态值实例和最后使用位置。

动态指令身份包括 `inst_id`、`static_instruction_id`、`stream_seq` 和 `iteration_path`。
`Registers.rename()` 为可重命名的输入输出绑定物理资源，生成运行期 `Uop`。
Uop 保存 Profile、物理源和目的、状态、开始/完成时间以及访存与对齐依赖。

## 按需评分准备

`core/execution/scoring_stream.py` 提供默认关闭的流式评分开关。开启开关且
`out_dir=None` 时，`build_scoring_stream()` 在共享静态布局上建立 `LifetimePlan` 与 `CanonicalCursor`。
游标根据 IFU/IDU 的需求生成 `DynamicInstruction`，准备好的程序保持空的指令元组。

`cursor_lifetime.py` 用入口、中间和出口各两组代表迭代分析源的末次使用与目的保留。
短循环逐组分析，长循环按实际迭代坐标查询代表类；最内层 unroll 保留 lane 顺序。
向量和谓词寄存器的 carried 状态只有在本轮直接产生新值、回写不变值或原样保留 entry
时参与压缩。多个状态之间的别名转交和嵌套 exit 可能跨多轮保留同一值；需要压缩这类
循环时，在生成动态指令前回退 eager，原因中包含 `alias-back-edge`。
组数不超过六的短循环完整枚举；标量和 UB 状态不占物理寄存器，不受这项检查限制。
代表事件数上限为 200,000，超过边界时记录原因并使用 eager 准备。
计数、生命周期缺失和运行预算错误均保留异常，执行阶段不会静默切换模式。

`prepare_scoring_stream(..., include_counters=True)` 从同一个外提后图计算谓词设置、
向量广播、循环内广播、横向归约和循环内 LOAD 五类计数。默认评分不构造这些计数。
一个流式计划和 Engine 各服务一次运行；`CoreVfCostModel` 可复用，每次创建独立计划、
查询缓存和硬件状态。异常退出会解除 IFU 的游标引用。

`scoring_mode` 为 `eager`、`scoring` 或带原因的 `eager-fallback:...`。
流式路径的 `scoring_event_count` 为实际生成的事件数，eager 路径使用 `-1`。

## 组件流转

```mermaid
flowchart LR
    IFU -->|指令供给| IDU
    IDU -->|派发进度| IFU
    IDU -->|传输与重命名| SHQ
    IDU -->|传输与重命名| LSQ[LSQ / LSU]
    SHQ --> OoO
    OoO --> EXQ
    EXQ --> EXU
    Registers -->|依赖与信用| IDU
    Registers -->|数据就绪| SHQ
    Registers -->|数据与对齐就绪| LSQ
    LoopControl -->|body 开放| IDU
    Membar -->|访存门控| LSQ
```

IFU 从动态指令 deque 或流式游标取指。Engine 根据 IDU 窗口空间取出指令，Membar 节点
交给控制器，普通指令进入 IDU。取指路径采用简化指令流模型，独立取指端口、I-cache
和分支预测时序超出其建模范围。

IDU 从队头顺序分发，检查 startup、循环开放、分发宽度、vector/predicate 目的信用、
SHQ/LSQ 容量和地址状态。队头受阻时结束本周期选择。`Engine.reservation()` 为传输中的
指令预留目的资源、队列位置和共用信用，`admit()` 完成实际重命名与入队。

IDU 按操作数位置判断微操作拆分。至少三个向量寄存器源、至少三个谓词寄存器源、
或合计至少两个向量及谓词寄存器目的，满足任一条件就拆分。重复读取同一寄存器按
多个位置计算。例如 `VMULA` 的累加器也作为源，`PAND` 的三个谓词源计入同一类。
普通 `VADD` 的两个向量源与一个谓词掩码分开计数。标量与 UB 地址不占寄存器源位置。

拆分指令占两个 IDU 派发位置，成功派发后结束本周期的派发。默认宽度为 5 时，
前三条普通指令后可继续派发一条拆分指令，前四条后则需等到下一周期。
单宽配置允许拆分指令独占一拍，理论极限模式跳过此限制。
拆分只影响 IDU，循环缓冲、后端队列和执行单元仍按一条指令处理。

COMPUTE 进入 SHQ，OoO 按数据就绪、合法端口、FU 轮转及 EXQ 容量分发。
EXQ 为每端口按 `execution_resource` 维护队列，未分组 form 按 ALU/SFU 排队。
各队列共享端口容量，从满足接收延迟和 EXU 条件的队首选择指令。
EXU 为 ADD_DUAL、ADD_CONV、MUL、MOV 和 LNEXP 分别维护下一次接收周期；
指令开始时按自身 self-II 更新对应子单元。EXU 同时检查端口带宽、例外 II、
完成 bank 和在执行容量，记录开始并在 latency 到期时完成。
同一子单元受阻时，其他子单元的就绪队首仍可参与选择。详细规则见[子 EXU 模型](execution_resources.md)。
关闭 EXQ 队列模型时，`OoO.issue_direct_from_shq()` 直接选择 SHQ→EXU 指令。

LOAD 和 STORE 进入 LSQ，由 LSU 仲裁。STORE 同时占用 SHQ 共用信用。
访存约束见[访存模型](lsu_model.md)。

## 循环缓冲与重取

A5 的循环缓冲可驻留 32 条指令。IDU 每成功派发一条指令，`IFU.on_dispatch()` 就更新本轮计数和派发时间。遇到同一最内层循环的下一轮首条指令时，`IFU.can_supply()` 根据上一轮长度判断能否直接回卷。等待重取期间，已派发的指令继续在后端执行。

对超出容量的循环，设上一轮首条指令派发于周期 t，共派发 N 条，IDU 每周期最多派发 B 条。末尾 W 条指令的派发可与重取重叠，前缀长度 P = max(0, N − W)。

- 前缀耗时从本轮首条指令派发算到第 P 条派发，包含首尾周期。P 为 0 时耗时为 0。
- 前缀额外等待为 max(0, 前缀耗时 − ceil(P/B))。
- 下一轮最早供给周期为 t + ceil(N/B) + 重取延迟 + 前缀额外等待。实际派发还需满足循环控制、地址和资源约束。

例如，40 条指令每轮按 5 条每周期派发，最后 12 条可与重取重叠。前 28 条用时 6 个周期时，两轮首条指令的派发间隔至少为 8 + 7 = 15 个周期。前 28 条若用时 10 个周期，最小间隔增至 19 个周期。

计数依据是循环外提和展开后实际经过 IDU 的指令。独立处理的屏障和输入中未表达的编译器标量指令均不计入 N。大量额外标量地址计算可能导致预测偏快。跨外层迭代、跨顶层块及理论极限模式跳过重取等待。参数见[配置说明](configuration.md#a5-循环缓冲与重取)。

## 单周期阶段

`Engine.run()` 和 `backend_step()` 按以下顺序推进：

1. 发布寄存器和 SHQ 的可见信用。
2. 接收传输到达的指令，重命名并入队。
3. 用 IFU 填充 IDU 窗口并接收 Membar。
4. 更新屏障阶段，计算 IDU 的分发预算。
5. 分发 IDU 指令，放入传输队列或直接后端接收。
6. 处理 SHQ 和源寄存器释放事件。
7. 处理 EXU/LSU 完成事件并更新生产者、资源和排空状态。
8. 更新依赖就绪，执行第一轮 LSU 仲裁。
9. 执行 OoO→EXQ 和 EXQ→EXU 流转，或直接计算发射。
10. 使用同一份剩余 UB 预算执行第二轮 LSU 仲裁。

阶段顺序决定零延迟资源的同周期可见性、forwarding 和屏障边界。

## 循环控制

`LoopControl` 记录各顶层 block 和嵌套循环的 VLOOP 起点、body 开放时间、最后分发
时间及迭代步距。`can_dispatch()` 查询当前指令所处循环的开放条件；
`notify_dispatch()` 更新反馈并触发后续 block 或循环。

动态展开已经确定指令顺序和迭代身份，LoopControl 为这些指令施加运行时开放门槛。
循环规则参考 count、嵌套关系、unroll 和最后分发位置。最内层 unroll 使用按
load/compute/store 分组的展开顺序；非最内层 unroll 和不能整除的次数会被能力检查拒绝。

循环开放状态按实际嵌套深度维护。流式评分关闭 VLOOP 历史记录，按已关闭边界回收嵌套
状态，并在 IDU 实际分发进入更大顶层块编号后清理旧块状态。当前块和预先开启的后续块
继续保留，前导指令也能使用所属块的调度入口。诊断路径保留历史记录；最后一块的残余
运行状态随 Engine 释放，调度状态峰值不随重复行数增长。
Canonical 循环的 `block_repeat=True` 将独立行表示为一份重复模板，并为各行保留顶层调度块。
模板位于顶层，count 为正、unroll 为 1，包含前导指令和一个无嵌套的行循环。
行循环之后可放置屏障。模板本身保留每行执行的前导计算，内部循环继续进行循环外提。
重复块使用区间元数据；内部完整值身份包含行坐标，日志中的迭代路径展示行内逻辑循环。

## 数据就绪与完成

普通寄存器依赖由 producer 的开始周期加 forwarding 决定。队列模型的计算消费者
使用 `max(0, forwarding-1)` 更新 SHQ ready，随后还受 EXQ 接收延迟约束。
LSU 查询普通源依赖、对齐状态和屏障，再施加端口与 UB 预算。

Engine 的 `active_uops` 登记尚未完成的指令，完成时按事件更新状态。
排空条件覆盖 IFU、IDU、传输、执行中指令和 Membar；尾部屏障的 retire 参与结果。
`cycles_executed` 为排空时的 cycle，`vf_end_cycle` 为最后指令完成或屏障退休的最大
cycle 加 VF drain。达到 `params.max_cycles` 时仍未排空会抛出异常。
