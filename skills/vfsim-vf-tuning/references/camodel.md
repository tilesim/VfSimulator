# 配置和运行 CAModel

## 环境检查

使用与目标 SoC 匹配的 CANN 工具链、编译器、开发头文件和 Simulator 组件。运行的是软件仿真，内置 Host 链接 libruntime_camodel，设备号 0 表示仿真设备。示例验证平台为 Linux x86_64、CANN 9.0.0、A5。对照本地安装清单检查，不支持的目标应换匹配的工具链及 VFSim 配置。

| 对象 | A5 示例取值 | 用途 |
|---|---|---|
| CAModel SoC | Ascend950PR_9599 | 选择模拟器目录与 NPU_TYPE |
| CCEC | dav-c310-vec | --cce-aicore-arch |
| CANN 头文件 | __NPU_ARCH__ == 3510 | 核对目标可用的重载 |
| VFSim | 对应 A5 的 configs/ | 预测时序、资源与指令覆盖 |

使用 [示例](walkthrough.md) 中的 CANN、RUN、SKILL、SIM。先查本机安装，检查命令只读。保留一个版本的 PATH 和 LD_LIBRARY_PATH，避免混用不同 CANN 的工具及运行库。

```bash
H="$CANN/$(uname -m)-linux"
for t in ccec ld.lld bisheng; do
  test -x "$CANN/bin/$t" || test -x "$H/bin/$t" || echo "missing $t"
done
ls "$H/include/acl/acl.h" "$H/pkg_inc/runtime/runtime/rt.h" || \
  find "$H" -path '*/acl/acl.h' -o -path '*/runtime/rt.h'
find -L "$CANN/tools/simulator" -name libruntime_camodel.so -print
```

内置工具按 --cann 查找 bin、主机平台目录和 tools/simulator、simulator 或主机平台下的 simulator。主机包含 acl/acl.h、runtime/rt.h、runtime/kernel.h，链接 ascendcl、runtime_camodel 等库。缺组件时按当前版本的 CANN 安装说明补齐。工程构建需要激活环境时，在独立 Bash 中用安装包提供的 set_env.sh，随后重新核对 ccec 位置。

```bash
if test -f "$CANN/set_env.sh"; then source "$CANN/set_env.sh"; fi
command -v ccec
```

内置工具可直接在干净 Shell 通过绝对路径启动。它对仿真子进程设置 ASCEND_TOOLKIT_HOME、ACL_PATH、NPU_TYPE、模拟库优先的 LD_LIBRARY_PATH 和独立日志目录。主机每次运行独占输出目录。公共环境要把 RUN 和 TMPDIR 放在获准目录内，使用合成数据，不传播用户原始输入。

## 运行一个新的单 VF

每个 case 一个目录。case.json 中的 kernel 是 extern "C" GM 入口名。--kernel 则是 VFSim 的可选 VF 选择器。两者可能不同。内置 [host.cpp](../assets/host.cpp) 对应单 block、单次 VF、仅 GM 指针参数。每个参数独立分配，长度可以不同，按 ABI 顺序传递。文件保存原始字节，避免把 .npy 文件头送入 GM。

```json
{
  "kernel": "poly",
  "soc": "Ascend950PR_9599",
  "arch": "dav-c310-vec",
  "buffers": [["x.bin", "x.bin"], ["y.bin", "gold.bin"]],
  "ccec_flags": ["--cce-simd-vf-fusion=false", "-mllvm", "-cce-aicore-vec-misched=0"]
}
```

每对为初始值、预期终值，相对 case.json 解析。只读输入两项相同，输出填哨兵并提供独立参考，原地更新的单个指针应保存初始和更新后两个文件。每对须等长且非空，包括 padding 和未覆盖范围。两个实参指向同一分配、运行时标量、特殊对齐、动态 workspace、多 VF 或多核要使用匹配的工程 Host。内置工具按字节比较每个参数。浮点容差任务在工程校验器中执行既定的 atol、rtol 和非有限值策略。

```bash
python3 "$SKILL/scripts/tune.py" baseline --case "$CASE" --source "$BASE" \
  --cann "$CANN" --runner "$BIN" --out "$RUN/check"
```

编译与执行步骤由 [camodel.py](../scripts/camodel.py) 实现。先编译 Host，再用 ccec -g -std=c++17 -c -O2、目标架构、--cce-aicore-only 和 case 选项生成 aiv.o，ld.lld -Ttext=0 静态链接为 kernel.o，最后 Host 注册 AIV ELF、拷入初值、执行并读回 actualN.bin。完整命令与日志保存在 host_build、compile、link、camodel 同名的 .json 和 .log 中。基线在 check/base/，复测在 final/rank-NN/。这些目录内也有各自的 kernel.cce。

生产任务沿用原版选项。示例的 -mllvm -cce-aicore-vec-misched=0 用于观察手排顺序。若生产使用默认重排，应在 case 中去掉这两个参数并重新测量原版和全部入围项。保留其他展开、融合、浮点和地址变换选项，一次只改变一个因素。

## 计时与排错

- **编译或链接失败**。查看第一个失败阶段的日志。检查头文件版本、目标宏、入口名、依赖库和实际命令。内置工具将源码复制为 kernel.cce，工程私有头文件需要绝对 -I 路径。独立 VF 优先使用自包含源码。
- **运行时提前退出、无日志**。检查 camodel.log、logs/ 与同目录的实际库。排除多个 CANN 版本或工程注入的路径冲突，用干净进程在 Linux 文件系统重试示例。缺模拟器时停在预测阶段，勿改用实卡 runtime。
- **数值失败**。按报错的 GM 参数和字节偏移还原 dtype、行、lane，检查初始化、stride、掩码、中性值和同步。修正后重测。输出全零或 unchanged 不能单凭计时成功判定通过。
- **计时失败**。内置工具只接收 core0.veccore0 的一次完整 VF。工程 Host 在实际 AIV 用 [measure.py](../scripts/measure.py) 配对 PC、ID 和起止周期。按 [多次调用计时](validation.md) 选择区间，不能随意挑最快的一次。
- **偏差超限**。先对齐调用次数和首尾、动态指令直方图、VLOOP、数据类型和访存模式，再排查标量控制、编译器改写、模型告警和寄存器溢出。按 [VFSim 诊断](screening.md) 找到差异，回到原始 CCE 校验。阈值是筛选策略，不能替代正确性或排序验证。
