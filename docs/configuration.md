# 配置参数

`configs/` 保存指令语义、微架构资源和时序数据。
`core/params/database.py::ParamDB` 提供参数查询，运行组件读取结构化
`UarchParameters` 和 `InstructionProfile`。

## 配置文件

| 文件 | 内容 | 使用位置 |
| --- | --- | --- |
| [instruction_catalog.json](../configs/instruction_catalog.json) | opcode、签名、operand、form、mode、地址语义、UB 预算和对齐操作 | API 参数绑定与指令校验、Core 入队 |
| [uarch.json](../configs/uarch.json) | 资源容量、传输延迟、循环、调度和屏障参数 | `loader.py`、`uarch.py`、执行组件 |
| [uarch_override_schema.json](../configs/uarch_override_schema.json) | Canonical 标量覆盖的字段类型及 Python/C++ 支持范围 | API 配置校验和共享表生成 |
| [isa.json](../configs/isa.json) | 指令 form 的 latency、FU、端口、`execution_resource` 及 VF startup/drain | 指令 Profile 解析 |
| [execution_resources.json](../configs/execution_resources.json) | 子 EXU 名称、forwarding 偏移和静态 II 推导系数 | 参数查询与 EXU 资源状态 |
| [timing_overrides.json](../configs/timing_overrides.json) | 偏离分组规律的有向 II、forwarding 指令对 | 参数查询与发射约束 |
| [forwarding.json](../configs/forwarding.json) | producer 到 consumer 的可用间隔 | 寄存器和对齐状态就绪查询 |
| [InitiationInterval.json](../configs/InitiationInterval.json) | self-II 及未分组指令的显式交叉间隔 | 子单元接收间隔与 EXU 发射仲裁 |

Catalog 提供语义声明，ISA、forwarding 和 II 提供执行时序。Catalog 的语义支持范围和
参数表的测量覆盖范围分别检查。`InstructionCatalog.compare_timing_config()` 返回
两份声明之间的差异供工具检查。

## 加载与覆盖

`loader.resolve_path()` 按以下顺序选择配置：显式路径、环境变量、默认候选文件。
环境变量为 `ISA_JSON_PATH`、`UARCH_JSON_PATH`、`FORWARDING_JSON_PATH`、
`II_JSON_PATH`、`EXECUTION_RESOURCES_JSON_PATH` 和 `TIMING_OVERRIDES_JSON_PATH`。
默认文件位于 `configs/`，loader 也检查根目录候选路径。
资源规则和例外表默认从所选 ISA 文件的同目录加载；环境变量可单独指定这两份文件。
本地缺少资源规则文件时，读取项目自带的 `configs/execution_resources.json`。
ISA 与 uarch 文件必须存在；可选 forwarding/II 文件缺失时使用查询回退规则。
例外表可按需提供；资源规则包含完整的系数声明，字段缺失或类型错误时加载失败。
格式错误、未知资源、无效指令对及字段类型错误会抛出异常。

`CoreVfCostModel` 创建时加载一次参数快照，连续调用 `run_vf_info()` 复用该快照。
配置文件或路径环境变量的更新在创建新的模型实例后生效。
每次运行创建独立的 `ParamDB`、查询缓存、警告记录和微架构状态；
VF 的 `uarch` 覆盖只作用于本次运行。forwarding 查询结果按 producer/consumer
Profile 对缓存，缓存值为相对周期数。

`resolve_uarch(db.base_uarch, vf_info.uarch)` 在已解析的基础配置上应用 VF 覆盖。
基础配置字段来自 `UarchParameters`；未知字段报错。Canonical 的 `uarch` 只接收
合同声明的标量字段，`membar_timing` 作为对象配置放在基础 `uarch.json`。
基础配置中未声明的字段使用 `core/params/types.py` 的 dataclass 默认值。

## 默认资源与调度

下表取自仓库的 `configs/uarch.json`，容量使用各组件的计数单位。

| 参数 | 配置值 | 作用 |
| --- | ---: | --- |
| `issue_ports` | 2 | EXU 端口数，模型支持 1 或 2 |
| `load_ports` / `store_ports` | 2 / 1 | 每周期 LOAD / STORE 发射数 |
| `ub_slots` | 2 | LOAD/STORE 共用的每周期发射槽 |
| `ub_bandwidth_bytes_per_cycle` | 512 | 每周期共享 UB 传输预算，单位 B |
| `IDU_window_width` / `IDU_issue_width` | 6 / 5 | IDU 窗口指令容量与每周期派发位置数。[拆分指令](execution_model.md)占两个位置并结束本拍派发。 |
| `LDQ_width` | 2400000 | LSU 等待队列容量 |
| `vreg_num` / `physical_predicate_registers` | 68 / 32 | vector / predicate 物理资源池容量 |
| `shq_depth` / `exq_depth` | 58 / 26 | SHQ 深度和每端口 EXQ 深度 |
| `exq_issue_inflight_cap_per_port` | 7 | 每端口在执行计算指令的上限，0 表示关闭限制 |
| `canonical_dynamic_instruction_limit` | 20000 | 展开后的动态指令上限，0 表示关闭限制 |
| `shq_to_exq_port_per_cycle` | 1 | 每个端口每周期 SHQ→EXQ 分发额度 |
| `consumer_release_start_offset` | 4 | 消费者开始到源引用释放的延迟 |
| `lsu_store_priority_preg_threshold` | 1 | 可用 vector 资源低于此值时优先考虑 STORE |

`enable_isu_queue_model=true` 使用 SHQ→EXQ→EXU 路径。
`shq_exq_dispatch_policy=fu_round_robin_exu0_reserve` 使用 FU 轮转及 EXU0 预留；
`exu0_reserve_lookahead=8`、`exu0_reserve_min_count=1` 控制预留扫描。
`enable_shq_credit_model=true` 启用 compute/store 共用信用。
`exq_capacity_counts_inflight=false` 使用队列占用进行 EXQ 容量核算。

`enable_cross_fu_ii` 控制直接发射路径中未分组指令的跨 FU 成对 II；子单元接收时间、
例外 II 和物理 EXU 单周期带宽始终生效。`enforce_same_cycle_src_hazard` 控制同周期
源冲突检查。`enable_exq_greedy_balance`、`predict_exq_issue_with_cross_fu` 和
`shq_exq_static_rr` 提供额外端口选择策略；其默认值在 `UarchParameters` 中均为 false。
`assert_start_release_integrity` 默认 true，检查源释放事件的完整性。

## 传输和信用延迟

| 参数 | 配置值 | 作用 |
| --- | ---: | --- |
| `idu_to_ooo_delay` | 1 | IDU 分发到后端接收的传输延迟 |
| `ooo_to_shq_delay` / `ooo_to_lsq_delay` | 1 / 1 | 后端接收后的计算/访存入队就绪延迟 |
| `exq_recv_delay` | 1 | EXQ 接收到可发射的延迟 |
| `shq_release_delay` | 1 | SHQ 信用释放延迟 |
| `idu_visible_preg_delay` / `idu_visible_shq_delay` | 0 / 0 | 释放资源反馈给 IDU 的可见延迟 |
| `idu_post_update_ready_latency` | 1 | IDU 发出指针更新后，同地址状态可继续分发的延迟 |

`enable_credit_visibility_delay=true` 使用可见信用反馈。
`use_explicit_idu_credit_bank=false` 使用资源查询扣除传输中预留的方式计算预算。
`global_shq_preg_gate=false` 按具体指令所需资源检查分发条件。

## 访存发射与地址就绪

以下字段在 `configs/uarch.json` 中配置，均为正整数。模型也接受单个 VF 的 `uarch` 覆盖。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `lsu_special_load_issue_width` | 1 | `VLD` 和 `VLDS` 中标记 `uses_special_load_slot` 的模式每周期共享此发射额度。两个 LSU 发射阶段合并计数，读端口、UB 槽位和字节带宽限制仍然生效。兼容旧名 `lsu_unpk_b16_issue_width`，同一配置中只能指定一个名称。 |
| `idu_offset_update_width` | 1 | IDU 每周期可并行更新的独立偏移数。共享同一偏移的读取只占一个更新名额。 |
| `idu_offset_ready_latency` | 2 | 从偏移更新开始到使用该偏移的指令可以派发的周期数。 |

`configs/isa.json` 的 `instructions.VLDS.implicit_offset_modes` 按模式启用 IDU 隐式偏移更新。缺省时沿用 NORM 和 UNPK_B16，空数组关闭此推断。未指定模式的普通 VLDS 按 NORM 处理。只有内层地址以正步长前进、同时存在重复使用同一地址区间的循环维度时才推断。显式 POST_UPDATE 仍使用原有依赖。组间步长按实际展开倍数计算，完全展开不增加组间等待。该配置独立于 LSU 特殊读端口。

模型按上一次迭代末尾 VSTS 的派发周期估计偏移更新起点。更新按首次使用的逆序分批进行，最后一批更新可与其他向量指令派发重叠。输入中已有显式地址后更新依赖时，沿用 `idu_post_update_ready_latency`，不会重复收取隐式偏移延迟。

循环反馈的返回延迟沿用 `max(0, loop1_min_feedback_gap - vloop_to_dispatch_delay)`，单位为周期。

向量写的多周期发射和分拍占用由 `configs/isa.json` 的 `store_mode_timing` 控制，详见[向量写时序](lsu_model.md#向量写时序)。

## 循环参数

| 参数 | 配置值 | 作用 |
| --- | ---: | --- |
| `initial_top_block_vloop_start_cycle` | 19 | 首个非空顶层 block 的 VLOOP 起点 |
| `vloop_to_dispatch_delay` | 2 | VLOOP 开始到 body 开放 |
| `idu_dispatch_start_advance` | 2 | IDU 相对 VF startup 提前开放的周期数 |
| `nested_vloop_initial_start_gap` | 1 | 初始嵌套 VLOOP 起点间隔 |
| `loop1_min_feedback_gap` | 7 | 下一层循环反馈的最小间隔 |
| `innermost_iter_dispatch_stride` | 1 | 最内层迭代开放步距 |

`isa.json.defaults` 提供 `vf_startup_cost=23` 和 `vf_drain_cost=12`。
循环控制、IDU 开放和数据依赖共同确定一条指令的实际发射周期。

## A5 循环缓冲与重取

以下字段均为非负整数，支持单个 VF 的 `uarch` 覆盖。

| 参数 | A5 配置值 | 含义 |
| --- | ---: | --- |
| `ifu_loop_buffer_size` | 32 | 每轮可驻留的指令条数。循环体恰好达到容量时仍可直接回卷。 |
| `ifu_loop_refetch_latency` | 7 | 超出容量时的额外取指延迟，单位为 cycle。设为 0 可关闭重取等待。 |
| `ifu_refetch_overlap_instructions` | 12 | 可与重取重叠的循环尾部指令数。设为 0 时，整轮派发阻塞均推迟下一轮供给。 |

仓库的 `configs/uarch.json` 默认开启重取等待。自定义架构配置文件省略 `ifu_loop_refetch_latency` 时，该值默认为 0。启用时 `IDU_issue_width` 必须为正整数。

重取延迟和可重叠指令数来自 A5 微基准拟合。供给时刻的计算及适用范围见[执行模型](execution_model.md#循环缓冲与重取)。

## 时序查询

`ParamDB.resolve_inst()` 根据 opcode、form、dtype 和指令类别构造缓存的 Profile。
form 优先精确匹配，查询可使用 `b16→fp16`、`b32→fp32` 备选。
缺失指令参数使用 latency=9；计算指令的默认 FU/端口为 ALU/EXU01，并记录 warning。

COMPUTE→STORE 的 forwarding 统一使用 `max(0, producer_latency-2)`，按指令类别匹配，
覆盖向量、谓词、scatter 等源依赖。该类查询直接应用公式。
其中 `2` 读取 `execution_resources.json.forwarding.compute_store_offset`。
其他 forwarding 按例外表、显式指令对、producer 的 `*`、资源规则的顺序查询。
两端均分组时使用 `max(2, producer_latency-offset)`，涉及 LNEXP 时 offset=3，
其他分组对 offset=4。例外表保留偏离规则的参数。
缺失 LOAD→STORE 对使用 6 cycles，其他缺失对使用 `max(0, producer_latency-3)`。
II 按例外表、显式指令对、资源规则查询。同组使用前条指令的 self-II，异组基础间隔为 1；
静态完成周期碰撞时加 1。缺失对在前条 latency 比后条大 1 时取 2，否则取 1。
跨资源基础间隔和静态碰撞修正量分别由 `ii.different_resource_interval`、
`ii.writeback_collision_penalty` 声明。缺失 II 使用 `InitiationInterval.json.defaults`，
latency 差等于该默认间隔时加上碰撞修正量。该文件缺少 `defaults` 时采用跨资源基础间隔。
缺失 forwarding 的偏移和 LOAD→STORE 默认间隔分别由 `forwarding.fallback_offset`、
`forwarding.load_store_interval` 声明；显式参数文件中的 `default/defaults` 可覆盖 fallback 偏移。
缺失参数记录于 `model_warnings.json`，精度覆盖需结合测量证据判断。
资源规则属于有依据的估计；逐对实测范围和运行时约束见[子 EXU 模型](execution_resources.md)。

## 理论模式

```bash
python3 main.py --trace INPUT.json --theoretical-limit-vloop-only --out_dir results/theory_vloop
python3 main.py --trace INPUT.json --theoretical-limit-vloop-only-legacy-forwarding-direct-issue --out_dir results/theory_direct
```

`apply_theoretical_limit_overrides()` 放宽窗口和队列容量，设置理论场景的传输及控制延迟。
`theoretical_limit_*` 字段覆盖对应场景参数。直接发射理论模式使用 SHQ→EXU 路径，
放宽资源约束并使用指定的 forwarding 口径。该结果用于比较结构约束下的参考周期。

## A5 模式与软件展开

`configs/cce_lowering.json` 保存目标 CANN wrapper 的物理指令及 SSA 依赖。
`isa.json.instructions.OP.memory_mode_latency` 可按 `catalog_mode` 覆盖访存 latency。
Profile 查询同时使用 opcode、form、dtype、类别和 memory mode。
`lsu_resource` 与正整数 `lsu_issue_interval` 声明共享 GSU 或块存储服务资源；
`align_state_latency` 声明状态发布间隔，默认值为 1。

forwarding 查询先检查例外；明确的 opcode alias、显式指令对和资源规则共同提供时序。
VDUP 表达向量源广播，VDUPS 表达标量源广播；两者使用各自的时序键。
A5 类型与实测覆盖见 [指令清单](a5_instruction_coverage.md) 和
[覆盖进度](instruction_coverage/a5/progress.md)。

## ISA 字段与资源回退

指令 form 保留 `dtype` 和时序属性；操作数类型由前端和 Canonical 值描述，
不在 ISA 中重复维护 `src_dtypes`、`dst_dtypes`。旧的指令级
`pipeline_startup_cost`、`pipeline_drain_cost`、`throughput`、
`data_load_cost`、`data_store_cost` 不再生成。VF 级 `vf_startup_cost`
和 `vf_drain_cost` 仍参与仿真。

A5 的 631 个计算 form 中有 153 个已确认细分 FU。其余 478 个保留回退：
`InstructionProfile.queue_name` 使用 ALU/SFU 大类，
`resource_key` 按 opcode/form 独立跟踪 self-II，不把整个大类视作同一 FU。
后续按[资源竞争实验](execution_resources.md)补齐分组并单独验证预测精度。
