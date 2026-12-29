# CCE、Ascend C、TileLang 与等效 VF

## 先确定比较单位

记录原始提交、算子入口、实际 dispatch 条件、全局 shape、切分后的每核数据量、VF 次数和尾长。沿调用图确认要修改的代码在该 shape 下确实执行。把形状特化、编译参数、输入和输出快照放在本次 RUN 下。一轮只比较相同有效输出。

用一张表追踪每个缓冲区的 GM 参数、UB 基址和大小、dtype、逻辑形状、物理 stride、读写范围、别名、初始值、写回和哨兵。再列出 VF 内每个循环的次数、步长、展开、跨迭代值、mask 更新及屏障。保留真实覆盖范围，避免以每条指令固定 256 B 推测访问宽度。

## 从源语言得到 CCE

### CCE

先用实际 kernel 编译运行，再提取单个 __VEC_SCOPE__ 函数。对运行时循环实参按当前 case 实例化。保留 UB 指针关系和初始化，GM 包装按“搬入、MTE2→V 同步、一次 VF、V→MTE3 同步、搬出”组织。可复制 [demo.py](../scripts/demo.py) 生成的 base.cce 修改。对齐参数顺序、拷贝字节数、UB 间隔和目标函数名。只有独立片段时补全同样的骨架。多个 VF 共享 UB 状态时先采集入口状态，再单测，最终按原顺序联测。

### Ascend C

1. 找到真实编译特化与 Reg / MicroAPI 调用区间。保留模板实参、LocalTensor 切片起点、寄存器类型、有效元素数和队列同步。通过工程构建日志获取 bisheng 或 ccec 的目标选项、宏和 include 路径，沿 [CANN 声明与实现](instructions.md) 展开封装。
2. 将每个寄存器操作映射到实际向量指令。高层 Add 可能展开为多条指令或整段循环。用编译结果和 CAModel 日志或真机性能记录确认。保持转换的舍入、饱和、合并语义及反向索引。将负载参数固化在单个 CCE 里，保留数据依赖。
3. 回写时只迁移有效的分块、交错、寄存器重排或指令替换。保留生产模板、队列申请释放和 GM 接口。重新构建同一实例，检查最终指令流与原 CCE 预期。

### TileLang-Ascend

先用原工程的 JIT 或 lowering 路径获取生成源码，确认源分支、作用域、静态展开、buffer scope 和生成的多个 VF。部分版本可按下例导出，prim_func 是已代入相同 shape 的函数，保留原工程 PassContext。

```python
from pathlib import Path
import tilelang

module = tilelang.lower(prim_func, target="ascend")
Path("lowered.cce").write_text(module.kernel_source, encoding="utf-8")
```

其他版本用工程实际的源码导出接口或保存传给编译器的输入。不要将手写 CCE 称为编译器产物。遇到 __simd_vf__、simd_inst::、宏及动态索引，按每个表达式和真实循环展开为独立 CCE。保留原始 lowering 产物和对应关系。分清 TileLang 自动调度、CCEC 重排和循环展开。回写 DSL 后必须再走完整 lowering → CCEC → 真机或 CAModel 实测，复查编译器是否消掉、融合或重新排序了关键操作。

## 等效改写示例

原语义为每个有效元素 y = (x × x) × x + x。A5 FP32 一个满向量有 64 个元素，示例实际输入保证整块。对于展开四路的第 j 路，元素索引为 256 × i + 64 × j。以下为第 1 路（j=0）。

```cpp
vlds(x0, x + i * 256, 0, NORM);
vmul(a0, x0, x0, mask, MODE_ZEROING);
vmul(b0, a0, x0, mask, MODE_ZEROING);
vadd(c0, b0, x0, mask, MODE_ZEROING);
vsts(c0, y + i * 256, 0, NORM_B32, mask);
```

每路内部顺序固定。四路输入只读、输出互不相交，因此允许把不同路的加载、乘法、加法和存储交错。遇到尾块要显式处理加载安全、谓词粒度和写回，不得仅屏蔽最后的 store。前端可按同样的独立链安排调度；编译器有权重新排序，最终以回写后实测为准。

## 接受等效 CCE 的证据

- 原始语言编译结果、独立 CCE 和 CPU 参考复用相同的初始字节。核对所有输出、状态、索引和 padding。缺原工程环境时标记源语言等价性未验证。
- 比对原版与独立 CCE 的动态指令数、各类操作、循环、访存字节、依赖与同步。记录独立包装改变的调用边界和寄存器压力。
- 若 VFSim 不能直接解析可编译 CCE，保留 executable.cce 与 predictor.cce 两份，建立候选 ID 对照。只改预测表示，禁止省掉有耗时的未知操作。使用工程 Host 对 executable.cce 复测。tune.py 的同源流程要求同一文件；双文件时分别调用 screen.py 与工程实测流程。
