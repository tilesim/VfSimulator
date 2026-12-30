# 参数配置

`core/params/loader.*` 读取配置，`database.*::ParamDB` 提供指令 Profile、forwarding 和 II 查询，`uarch.*` 解析资源配置并应用 VF 覆盖。结构化参数定义位于 `types.h`。

| 文件 | 内容与使用方式 |
| --- | --- |
| `configs/instruction_catalog.json` | opcode、操作数、form、mode、对齐操作及访存预算的语义声明 |
| `configs/cce_lowering.json` | CANN 软件 wrapper 的物理指令与 SSA 依赖规则 |
| `configs/uarch_override_schema.json` | Canonical 配置覆盖的字段类型与支持范围 |
| `configs/uarch.json` | 队列、寄存器、端口、带宽、循环及屏障参数 |
| `configs/isa.json` | 各指令 form 的 latency、FU、端口与 VF startup/drain |
| `configs/execution_resources.json` | 子 EXU 分组、forwarding 偏移和静态 II 推导系数 |
| `configs/timing_overrides.json` | 偏离分组规则的有向 II 与 forwarding 指令对 |
| `configs/forwarding.json` | producer 到 consumer 的数据可用间隔 |
| `configs/InitiationInterval.json` | 前后指令在同端口的发射间隔 |

Catalog、软件展开和覆盖字段表编译在 `api/generated/*.inc` 中；变更其语义声明时同步维护对应数据表并重新构建。ISA、uarch、forwarding、II、资源规则和例外参数文件在模型构造时读取。

## 文件选择与快照

环境变量 `ISA_JSON_PATH`、`UARCH_JSON_PATH`、`FORWARDING_JSON_PATH`、`II_JSON_PATH`、`EXECUTION_RESOURCES_JSON_PATH` 和 `TIMING_OVERRIDES_JSON_PATH` 可分别指定参数文件。显式环境路径优先，其次查找模型 `baseDir` 下的 `configs/` 和根目录候选文件。ISA 和 uarch 必须存在，forwarding/II 缺失时采用查询回退规则。资源规则及例外默认与所选 ISA 同目录；本地缺少资源规则时读取项目自带的 `configs/execution_resources.json`。格式、类型或表格单元无效时抛出异常。

`CoreVfCostModel` 构造时加载只读 `ParamBundle`。同一实例连续调用 `runVfInfo()` 复用快照；配置文件和路径环境变量的更新在创建新模型后生效。

每次运行创建独立的 `ParamDB`、指令与 forwarding 查询缓存、警告记录和微架构状态。VF 的 `uarch` 覆盖仅作用于本次运行。forwarding 缓存键包含 producer 与 consumer 的 opcode/form，缓存值为相对周期数。

`resolveUarch()` 合并结构化基础配置和 Canonical 标量覆盖，并检查资源约束。`membar_timing` 对象在基础配置中设置。未显式提供的资源字段使用 `UarchConfig` 的默认值。

## 时序查询

`ParamDB::inst()` 返回缓存的 `InstructionProfile`，提供 latency、FU、指令类别和允许的 EXU 端口。查询区分 opcode、form、dtype、类别和 memory mode。form 优先精确匹配，支持 `b16→fp16`、`b32→fp32` 备选。缺失指令参数采用 latency=9，计算指令默认使用 ALU 和两个 EXU 端口，并记录警告。

COMPUTE→STORE 的 forwarding 使用当前 producer latency 减 `forwarding.compute_store_offset`，并截断到非负值。其他 forwarding 按例外、显式指令对及 wildcard、分组公式、缺失回退查询。资源公式、下限和偏移量均读取 `execution_resources.json`。同组 II 使用 producer 的 self-II；异组及静态碰撞修正读取该文件的 `ii`。缺失 II 使用 `InitiationInterval.json.defaults` 与碰撞修正参数。警告通过 `model_warnings.json` 输出，完整规则见[子 EXU 模型](execution_resources.md)。

理论场景通过 `CoreVfCostModel` 构造参数 `vloopOnly`、`directIssue` 或对应的 `theoretical_limit_*` 配置字段启用，用于放宽结构资源后的周期比较。

## 访存发射与地址就绪

以下字段在 `configs/uarch.json` 中配置，均为正整数。C++ 模型也接受单个 VF 的 `uarch` 覆盖。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `lsu_special_load_issue_width` | 1 | `VLD` 和 `VLDS` 中标记 `uses_special_load_slot` 的模式每周期共享此发射额度。两个 LSU 发射阶段合并计数，读端口、UB 槽位和字节带宽限制仍然生效。兼容旧名 `lsu_unpk_b16_issue_width`，同一配置中只能指定一个名称。 |
| `idu_offset_update_width` | 1 | IDU 每周期可并行更新的独立偏移数。共享同一偏移的读取只占一个更新名额。 |
| `idu_offset_ready_latency` | 2 | 从偏移更新开始到使用该偏移的指令可以派发的周期数。 |

`configs/isa.json` 的 `instructions.VLDS.implicit_offset_modes` 按模式启用 IDU 隐式偏移更新。缺省时沿用 NORM 和 UNPK_B16，空数组关闭此推断。未指定模式的普通 VLDS 按 NORM 处理。只有内层地址以正步长前进、同时存在重复使用同一地址区间的循环维度时才推断。显式 POST_UPDATE 仍使用原有依赖。组间步长按实际展开倍数计算，完全展开不增加组间等待。该配置独立于 LSU 特殊读端口。

模型按上一次迭代末尾 VSTS 的派发周期估计偏移更新起点。更新按首次使用的逆序分批进行，最后一批更新可与其他向量指令派发重叠。输入中已有显式地址后更新依赖时，沿用 `idu_post_update_ready_latency`，不会重复收取隐式偏移延迟。

循环反馈的返回延迟沿用 `max(0, loop1_min_feedback_gap - vloop_to_dispatch_delay)`，单位为周期。

## A5 资源与参数

`IDU_window_width` 与 `IDU_issue_width` 分别指定 IDU 窗口容量与每周期派发位置数，默认值为 6 和 5。
[拆分指令](execution_model.md)占两个位置并结束本拍派发。

`isa.json.instructions.OP.memory_mode_latency` 可按 `catalog_mode` 覆盖访存 latency。
`lsu_resource` 与正整数 `lsu_issue_interval` 定义共享 GSU 或块存储服务资源；
`align_state_latency` 定义状态发布间隔，默认值为 1。

`VST` 和 `VSTS` 在 `isa.json` 中共用 `STU_VECTOR`。`store_mode_timing` 按模式覆盖写通路占用时间。`lsu_issue_interval` 为正整数，表示发射后到下一次允许使用同一资源的最短间隔。`ub_write_beats` 默认为 1，也可以设为 2，每个周期占一个 UB 槽位及一个写端口，均分 Catalog 中的总字节数。间隔必须至少覆盖所有请求。`setup_cycles` 默认为 0，表示在上一条写的最后一个 UB 请求之后、当前写的首个请求之前至少留出的准备周期。准备时其他就绪读仍可发射。

| 模式 | 发射间隔 | UB 请求数 | 准备周期 |
|---|---:|---:|---:|
| 普通向量写 | 1 | 1 | 0 |
| `ONEPT_B8`、`ONEPT_B16`、`PK4_B32` | 5 | 1 | 0 |
| `INTLV_B8`、`INTLV_B16`、`INTLV_B32` | 2 | 2 | 1 |

例如，`INTLV_B16` 在第 t 和 t+1 周期各使用 256 B。下一条普通写最早可在 t+2 发射，下一条 `INTLV` 最早在 t+3 发射。慢写的通路等待可与准备时间重叠。每条指令仍只产生一次开始和完成事件，`memory_mode_latency` 单独控制完成延迟。

EXU 的 `exq_issue_inflight_cap_per_port` 默认值为 7；值为 0 时关闭在途容量限制。
子单元 self-II 接收时间、指令对例外、单周期发射和完成带宽分别参与调度，详见
[执行模型](execution_model.md)和[指令时序](instruction_timing.md)。

A5 参数范围、实测来源、同编码继承与缺口分别记录在
[覆盖清单](a5_instruction_coverage.md)和[覆盖进度](instruction_coverage/a5/progress.md)。

## A5 循环缓冲与重取

以下字段均为非负整数，支持单个 VF 的 `uarch` 覆盖。

| 参数 | A5 配置值 | 含义 |
| --- | ---: | --- |
| `ifu_loop_buffer_size` | 32 | 每轮可驻留的指令条数。循环体恰好达到容量时仍可直接回卷。 |
| `ifu_loop_refetch_latency` | 7 | 超出容量时的额外取指延迟，单位为 cycle。设为 0 可关闭重取等待。 |
| `ifu_refetch_overlap_instructions` | 12 | 可与重取重叠的循环尾部指令数。设为 0 时，整轮派发阻塞均推迟下一轮供给。 |

仓库的 `configs/uarch.json` 默认开启重取等待。自定义架构配置文件省略 `ifu_loop_refetch_latency` 时，该值默认为 0。启用时 `IDU_issue_width` 必须为正整数。

重取延迟和可重叠指令数来自 A5 微基准拟合。供给时刻的计算及适用范围见[执行模型](execution_model.md#循环缓冲与重取)。
