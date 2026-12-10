# VF 优化工具

TileSim 可以从同一个 wheel 显式调用寻优 API；普通预测不会运行搜索：

```python
from vfsimulator.optimizer import SearchOptions, optimize_from_program

result = optimize_from_program(program, options=SearchOptions(unroll=True, allow_reorder=True))
print(result.baseline_cycles, result.best_cycles, result.plan.loops)
# result.best_program 可直接交给 predict_from_program 复算。
```

两个选项默认均为 False。搜索按源序逐个处理最内层循环，每个候选都按整个 VF 评分；
搜索结束后，仅当整个 VF 相比原始 baseline 的预测周期降幅严格超过 2.5% 时才接受优化；
否则返回原程序、原周期和空计划。计划中的 path 是从程序根开始的零基索引，
order 的条目是（原循环体内位置，展开副本编号）。输入程序不被修改。

- 自动展开仅考虑原倍数为 1、次数为整数字面量、能整除的 2 到 8 倍；不生成尾循环。
- 仅展开时比较按副本顺序复制和合法的同位置交错模板（ABCABC / AABBCC）；联合搜索还可部分交错或优先调度关键链。
- 仅重排时保留原展开倍数。只读地址状态不阻止展开，各副本保留指针身份并改写迭代偏移。屏障、不支持的指令及更新地址状态的操作是重排边界；
  含这些操作的循环不自动展开。输入契约：上游必须用显式 membar 表达所有需要保序的 UB 读写。
  optimizer 不用地址别名补顺序边；这并不表示实际地址不重叠，也不改变 core 的访存时序模型。
- 每个新候选的源级寻优预算为 32 个向量、7 个谓词；不是硬件容量。任一超限或候选超过仿真周期预算就跳过，基线失败仍报错。返回的 prediction 是最终选中程序的估时与诊断，无需为取得周期再跑一次。
- 不推断 UB 别名与访问区间依赖。调用方须确认允许交错的访存不存在未显式表达的顺序依赖；仅开启展开也可能交错副本。
- 这是源码活跃值估计，不保证编译后绝无 spill；评分仍是 VFSim 预测，不是 CAModel 实测。

旧版脚本优化器已移除。DAG 可视化仍由 [visualize_dag.py](../tools/visualize_dag.py) 提供。
需要比较外部优化器结果的回归用例，应在用例配置中显式指定 `optimizer` 脚本路径。
