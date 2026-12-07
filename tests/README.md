# Python 测试

```bash
python3 -m pip install '.[test]'
python3 -m pytest -q tests
python3 tools/sync_python_package.py --check
```

输入、值版本化、执行组件、寄存器、LSU、循环、屏障、II、完成带宽和参数查询测试
使用 `VFtest/` 中的固定输入及独立组件实例。
`core_support.py` 负责准备程序、组装 Engine 和读取执行事件。

`test_program_api.py`、`test_program_predicates.py` 检查 TileSim 对象、显式 storage、
循环、谓词、UB 别名、访存状态和输出开关。
`test_tilesim_integration.py` 检查单次语义校验、标量广播、读写依赖、地址单位、
配置快照复用及更新后的重新加载。
`test_vfsimulator_package.py` 检查生成包与源码一致及命名空间模型的结果。
`test_carried_lifetime.py` 检查跨轮值转交、流式回退、unroll 和寄存器压力；
`test_loop_state_retirement.py` 逐周期核对分发判断，并检查重复行的调度状态峰值。
`test_tilesim_scoring_stream.py` 同时验证源码入口和安装包入口的开关、日志与别名回退。

独立安装 wheel 后还需从仓库外验证包资源与真实 TileSim 调用。
带有外部 Native runner 的 Python 对照测试通过 `VFSIM_NATIVE_RUNNER` 选择匹配的可执行文件。

`loop_invariants` 用例检查固定 mask、标量反馈、嵌套外提和循环出口；共享 pass 位于 `core/execution/optimization.py`。

`test_execution_resources.py` 检查子单元接收状态、例外穿插、forwarding/II 参数及迁移值；TileSim 与安装包测试覆盖资源配置和例外表更新后的缓存失效。
