# 查询未知指令和参数

从目标工具链查声明和实现，再查 VFSim 覆盖。以下路径在 Linux CANN 9.0.0 的 A5 工具链上核过。版本变化时按文件名搜索，先确认头文件来自同一套编译器。

## 1. 查 CANN

先在可编译的 BASE 上查看实际预处理宏。以下命令使用示例编译目标。有的 CANN 将目标专属定义放到 include/npu_arch_3101/ 等子目录中。仓库中 9.0.0-beta.1 的覆盖表记录了 3101，本例 9.0.0 在同一 dav-c310-vec 参数下输出 3510。依据当前宏和预处理结果选择重载。

```bash
"$CANN/bin/ccec" -E -dM --cce-aicore-arch=dav-c310-vec --cce-aicore-only "$BASE" \
  | grep -E '__NPU_ARCH__|__DAV_'
```

```bash
H="$CANN/$(uname -m)-linux"
find -L "$H" -name '__clang_cce_vector_intrinsics.h' -o -name 'cce_aicore_intrinsics.h'
find -L "$H/asc" -name '*reg_compute*' | head -30
```

| 相对于 H 的路径 | 查什么 |
|---|---|
| ccec_compiler/lib/clang/*/include/__clang_cce_vector_intrinsics.h | vlds、vsts、vselr、vcvt 等 intrinsic 的宏、重载、参数顺序和目标条件 |
| 同目录 __clang_cce_vector_types.h、__clang_cce_types.h、__clang_cce_defines.h | 向量、谓词和枚举类型；有些枚举也定义在 intrinsic 头中 |
| 同目录 cce_aicore_intrinsics.h、__clang_cce_aicore_intrinsics.h | GM/UB 拷贝、标志和其他核内接口 |
| asc/include/basic_api/reg_compute/kernel_reg_compute_*_intf.h | Ascend C 对外的 Reg 函数接口 |
| asc/impl/basic_api/reg_compute/dav_c310/kernel_reg_compute_*_impl.h | A5 的 dtype 检查、指令选择和软件展开。重点看 datacopy_load、datacopy_store、vec_binary、vec_reduce、gather_mask 等 |

以 VSELR 为例，查宏展开点和实际使用，不只查函数名。

```bash
grep -inE 'vselr|__VF_VSELR' "$H"/ccec_compiler/lib/clang/*/include/__clang_cce_vector_intrinsics.h
grep -nE 'GatherImpl|vselr|SupportType' \
  "$H/asc/impl/basic_api/reg_compute/dav_c310/kernel_reg_compute_gather_mask_impl.h"
grep -in 'VSELR' "$SIM/configs/instruction_catalog.json"
grep -ri -m 1 --include='*.cce' 'vselr(' "$SIM/VFtest/cce" | sed -n "1,10p"
```

在该版本的 GatherImpl 中，数据按 1、2、4 字节分支重解释，使用等位宽无符号索引。32 位浮点重排需核实位重解释和 uint32 调用形式，不能把浮点数值转成整数再转换回来。用带 lane 编号的向量测试恒等、逆序、组内广播和边界索引。VSELR、VSELRV2 和带谓词的 VSEL 分开核对。

## 2. 查 VFSim

- 解析支持看 configs/instruction_catalog.json 的指令名、signature、forms、roles，再看 configs/cce_lowering.json 和 api/cce 下的 software、normalization、parser。纯 C++ 路径为 api/cce，混合仓的 C++ 在 native/api/cce。指令拼写和动态 opcode 可能不同，例如标量广播 vdup 可能落到 VDUPS。
- 时序看 configs/isa.json、execution_resources.json、InitiationInterval.json、forwarding.json、timing_overrides.json，结合 docs/instruction_timing.md、docs/execution_resources.md。先确认 producer 和 consumer 的具体 form。self-II 约束资源再次接收，forwarding 约束依赖数据可用，latency 用于完成时间。三者分别核对。
- 查 docs/a5_instruction_coverage.md、docs/instruction_coverage/ 与 VFtest/cce/ordinary_instructions/ 中相近的调用。Catalog 接受某种形式只代表输入能通过，仍需核实时序来源和模型告警。

## 3. 验证最小用例

保留必要的加载、掩码和输出，构造目标 dtype 下最小可执行 VF。在真机或 CAModel 验证每个 lane 的数据、写回范围与真实指令，再检查 VFSim 的动态操作数和告警。如果目标重载不可用，选择有数值证明且能编译的等效实现。模型缺参数或指令时把受影响策略单列实测，记录未知项，避免按零开销或猜测语义参与排序。
