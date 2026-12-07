# C++ 测试

通过 CTest 运行输入、硬件组件与时序测试：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVFSIM_BUILD_TESTS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

| 测试 | 内容 |
| --- | --- |
| `input_api_test.cpp` | Canonical JSON、Catalog、定义与作用域校验 |
| `cce_test.cpp` | CCE 解析、类型与软件展开、完整 Canonical 预期结果 |
| `components_test.cpp` | OoO、EXQ、EXU、self-II 历史和完成周期预留 |
| `parameters_test.cpp` | 参数加载、快照复用、查询及缺失项回退 |
| `predicate_register_test.cpp` | 谓词重命名、依赖与寄存器资源 |
| `address_state_test.cpp` | 地址更新与访存依赖 |
| `membar_timing_test.cpp` | 屏障接收、门控和时序 |
| `programmatic_test.cpp` | Builder、循环作用域和对象输入 |
| `carried_lifetime_test.cpp` | 多级 carried 状态转交、last-use 对齐、流式回退和寄存器不足时的错误一致性 |
| `loop_state_retirement_test.cpp` | 回收前后逐周期分发判断一致，重复行数增长时调度状态峰值保持有界 |

固定输入位于 `VFtest/cce/`、`VFtest/canonical/` 与 `VFtest/json/`。
构建直接使用 C++ 源码和 `api/generated/` 数据表。

## 流式生命周期检查

代表迭代法只对已证明安全的寄存器 carried 关系进行压缩：由本轮直接指令产生新值，
回写循环不变值，或将同一个 entry 原样保留。多个状态之间的别名转交可能让值跨多轮存活；
嵌套循环的 exit 也不一定产生新值。无法完整枚举这些关系时，在执行动态指令前
回退 eager，`scoringMode` 中会包含 `alias-back-edge`，不修改时序参数或忽略依赖。
标量和 UB 状态不进入物理寄存器 RAT，不受这项回退检查限制。

能够完整枚举的短循环（按 unroll 后的组数判断）仍可使用流式路径。
测试逐条比较可流式输入的 source last-use 和 destination keep 标记，
并在不同循环次数、unroll 和寄存器数量下比较两条路径的周期或错误结果。

## 循环状态回收

数值流式评分只在确认 IDU 已分发到更大的 top-block ID 后，回收旧块的运行态调度记录。
保留当前块与预先开启的后续块，不依据单条指令的结束标记立即清理当前块。
这样也能处理不携带循环层级 key、但仍属于上一块的前置指令。

最后一个块可以保留到 Engine 析构；要求的是状态峰值不随重复行数增长，而不是运行中清空全部表。
诊断日志路径仍保留历史状态。测试覆盖重复行模板、空块、多层嵌套和不同分发停顿，
逐周期比较回收开启与关闭时的分发条件，并检查调度状态的峰值。
