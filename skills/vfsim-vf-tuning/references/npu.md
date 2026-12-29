# 用真机替代 CAModel

已获授权且目标 NPU 可用时，基线、单因素对照、Top 10 复测和回写验收均可直接使用真机。无需安装 CAModel 组件。保留 VFSim 的预测、诊断与快筛步骤。若从 CAModel 切换到真机，先在真机重测原版。不同设备或计时范围分开报告。

## 接入项目已有的实卡测试程序

优先复用工程的真机编译、加载、输入和校验代码。为其提供一个可执行脚本，路径记作 NPU_RUNNER。由项目指定已分配的设备。内置 assets/host.cpp 只用于 CAModel。真机入口由 [npu.py](../scripts/npu.py) 通过以下约定调用。

```bash
"$NPU_RUNNER" --case "$CASE" --source "$CANDIDATE_CCE" \
  --reference "$BASE_CCE" --out "$TRIAL_DIR"
```

- CASE 是本次工程测试配置，固定目标卡、shape、dtype、分块、随机输入、编译选项、校验规则和重复次数。在指定目录写日志、二进制和 device.json，保留两份 CCE 原样。基线阶段 source 与 reference 内容相同。
- 对两个版本分别编译、预热并核对独立 golden。两版都通过才写 golden_pass=true。用同一 stream 的设备计时或可信的 VF 硬件计数，交替原版和候选的运行顺序。排除构建、传输和输出校验时间。短 kernel 优先使用 [NPU 图回放](validation.md)，先按实际重复次数折算每次耗时。
- 每个样本始终按 [原版, 候选] 顺序记录，至少 3 对，建议 24 对。失败时返回非零状态。以下仅示范 device.json 格式。

```json
{
  "device": "A5-card0",
  "workload": "poly-fp32-4096-block1-O2",
  "metric": "kernel_us",
  "golden_pass": true,
  "pairs": [[3.5,3.3],[3.6,3.4],[3.5,3.4]]
}
```

## 计时范围

| metric | 含义 | 如何验证 VFSim |
|---|---|---|
| vf_cycles | 与 VFSim 对齐的单次 VF 周期 | 核对起止边界和调用次数，按原有阈值检查绝对相对误差 |
| kernel_us | 包含该 VF 的 kernel 每次执行耗时 | 仅比较优化方向与相对收益，单列搬运、同步等影响 |
| operator_us | 完整算子每次执行耗时 | 评估实际算子收益，记录命中路径和测试范围 |

后两类的 baseline.json 会写入 calibration=relative_only 和 signed_error_pct=null。passed 只表示基线可继续做相对比较。选 2～5 个结构不同的对照先核对变化方向，若排序明显失效则缩小搜索范围、增加实测。禁止用标称频率把整段 kernel 或算子耗时折算成单 VF 周期。

## 运行

按 [示例](walkthrough.md) 构建 VFSim 并准备等效 CCE，把 CASE、BASE 和 NPU_RUNNER 设为实际绝对路径。使用新的输出目录。

```bash
python3 "$SKILL/scripts/tune.py" baseline --runner "$BIN" --source "$BASE" \
  --case "$CASE" --npu-runner "$NPU_RUNNER" --out "$RUN/check"
# 诊断基线，按当前 VF 的约束生成候选后执行快筛
python3 "$SKILL/scripts/screen.py" --runner "$BIN" --gate "$RUN/check/baseline.json" \
  --baseline "$BASE" --candidates "$RUN/search/variants" --top 10 --out "$RUN/ranking"
python3 "$SKILL/scripts/tune.py" final --case "$CASE" --npu-runner "$NPU_RUNNER" \
  --baseline "$RUN/check" --ranking "$RUN/ranking" --out "$RUN/final"
```

每个候选都配对重测原版。按候选中位数 / 同组原版中位数从小到大选优，summary.json 的 reference 是优胜者同组的原版中位数。无收益时保留原版。检查逐轮胜场、离散度、静态资源及回写后的表现。若无法接入脚本，可手动用同一工程基准复测 shortlist.csv，保存相同字段。
