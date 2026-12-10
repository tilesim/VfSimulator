# VF 优化工具

TileSim 可以从同一个 wheel 显式调用寻优 API；普通预测不会运行搜索：

```python
from vfsimulator.optimizer import SearchOptions, optimize_from_program

result = optimize_from_program(program, options=SearchOptions(unroll=True, allow_reorder=True))
print(result.baseline_cycles, result.best_cycles, result.plan.loops)
# result.best_program 可直接交给 predict_from_program 复算。
```

两个选项默认均为 False。搜索按源序逐个处理最内层循环，每个候选都按整个 VF 评分；
只有严格缩短周期才替换原方案。计划中的 path 是从程序根开始的零基索引，
order 的条目是（原循环体内位置，展开副本编号）。输入程序不被修改。

- 自动展开仅考虑原倍数为 1、次数为整数字面量、能整除的 2 到 8 倍；不生成尾循环。
- 仅展开时按副本顺序复制循环体；联合搜索还尝试关键链优先和同位置指令交错。
- 仅重排时保留原展开倍数。屏障、不支持的指令及带地址状态的操作是重排边界；
  含这些操作的循环不自动展开。不证明访存不相交，就保留可能冲突的访问顺序。
- 评分是 VFSim 预测，不是编译器的 spill 检查，也不是 CAModel 实测。

旧版脚本优化器已移除。DAG 可视化仍由 [visualize_dag.py](../tools/visualize_dag.py) 提供。
需要比较外部优化器结果的回归用例，应在用例配置中显式指定 `optimizer` 脚本路径。
