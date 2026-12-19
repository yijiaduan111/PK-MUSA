# MUSA MCU 硬件反馈与迁移后端到端验证

## 目标与范围

在迁移后的 S4000 上验证候选生成、编译、正确性检查、MUSA Event 计时和后续优化反馈。实验从此前 Wiki 消融题目中选择 L1/P18 与 L2/P54。

新增加一组同机 Wiki-only 对照，用于区分硬件反馈与机器、SDK、运行时间变化带来的影响。每组每题五次尝试，沿用三次第一阶段与两次第二阶段的预算，总计二十次候选尝试。两题的小样本用于发现问题，无法支持总体收益或统计显著性结论。

## 环境

| 项目 | 配置 |
|---|---|
| 优化框架 | `/root/autodl-tmp/PK-MUSA` |
| 独立 benchmark | `/root/autodl-tmp/KernelBench-MUSA` |
| 设备 | 单张 MTT S4000 48 GB，mp_22 |
| Driver 与 SDK | 5.2.0-server 与 MUSA SDK 5.2.0 |
| Torch 与 Torch-MUSA | 2.11.0.post1 |
| MCU | 独立解包的 Moore-Perf-Compute 1.3.1 |
| MCU 启动器 | `/root/autodl-tmp/mcu-1.3.1/mcu` |
| 结果根目录 | `/root/autodl-tmp/experiments/mcu-wiki-20261219` |

未升级驱动、SDK 或 BIOS。API 凭据位于代码仓库之外，不进入实验请求记录和 Git。

## 实验保持的配置

- 生成模型为 `gpt-6-astra`，使用之前的 Responses API 配置。
- 全源码编辑，保留既有多模型讨论结果与两阶段搜索。
- 两组使用完全相同的缓存讨论 portfolio，防止讨论随机性成为额外变量。
- Wiki 启用，跨任务经验日志关闭。
- 局部自动调参和其他新策略关闭。
- 正确性为两组官方输入，`atol=rtol=1e-3`，两次 warmup 与五次重复计时。
- 每组独立编译缓存、评测目录和请求记录，单卡串行运行。
- 按 P18 对照、P18 MCU、P54 MCU、P54 对照的次序执行。
- 未以旧实验候选作为搜索起点。旧候选只用于独立迁移和采样烟雾测试。

## 实现链路

```text
官方 judge 接受候选
  → evaluator 找到完全相同源码的构建制品
  → 独立 MCU worker 加载已编译的扩展
  → warmup
  → 标记一次官方输入的 candidate forward
  → 参考输出与候选输出在 CPU 上比较
  → 解析标记范围内的 MCU launch 与计数
  → 有限长度 hardware_feedback
  → 下一轮 plan 请求
  → 既有 code 与 judge 流程
```

`src/evaluation/musa_profile.py` 负责采样、报告解析与制品关联。`musa_profile_worker.py` 复用 benchmark 的模块加载、扩展调用计数和输出校验工具。benchmark 仍负责正式正确性判定与 MUSA Event 评分。

第一阶段至多采样一个正确候选。第二阶段将已通过正确性检查的候选重新作为 root 评测，并在首次 plan 前重新采样该 root。这样后续阶段使用自身制品对应的证据。

编译失败或错误候选不采样。MCU 不可用、超时、计数异常、报告缺失或 replay 失败时记录 unavailable，继续原有搜索，保留已经通过官方评测的候选。

CUDA 原有采样入口保留，MUSA 通过 evaluator 的可选方法接入。

## 反馈字段与解释边界

采集 duration、MP active/elapsed cycles、MP compute throughput、MP memory throughput 和 L1 hit rate。反馈包含候选代码 hash、观测 node、采样范围、launch 数量、耗时最高的四个 launch 及其计数。完整报告和所有原始行留在 profiles 目录。

- 只向模型提供标记 candidate forward 对应的 launch。
- 库函数内部 kernel 也可能是候选实现的一部分，会如实保留。
- MCU duration 受到插桩和 replay 影响，不能替代 Event 计时或加速比。
- MP memory throughput 无法直接解释为 DRAM 带宽。
- 单次官方输入采样不支持任意 shape 的瓶颈结论。
- 不推断未采集的 occupancy、寄存器限制或设备带宽。
- launch 与报告无法准确关联时拒绝提供证据。
- MCU 可能在输出错误后返回零退出码，因此同时检查错误文字、非空报告、数值有效性和 workload 校验结果。

## 迁移时发现并修复的问题

Torch-MUSA 2.11 删除了旧 builder 依赖的私有 `_get_musa_arch` 函数。独立 benchmark 的 `runtime_fingerprint()` 改用公开的 `torch.musa.get_device_capability(0)`，保持架构指纹格式为 `mp_22`。两组实验使用相同的修复版本，并重新计算源码 pin。

原始 MCU 烟雾测试把 GPU 正确性比较操作一起采样，触发计数采样重叠和无效数值。独立 worker 已将比较转到 CPU，保持正式 judge 不变。完整 forward 的默认 1 MiB MCU buffer 仍会溢出，因此采样命令使用 16 MiB buffer 和较低采样频率。duration 与 cycle 是核心计数，必须为有限正数。某个可选百分比计数若无效会从该 launch 摘除并在反馈中显示为空，不会用它构造结论。

框架 inventory 要求完整的 250 题清单。实验仅重新审计两道被选题目，再用带逐项 provenance 的清单保留其余历史审计记录。其余 248 题没有在新服务器重新审计，不能把这份合并清单解释为新机全量验证。

## 已完成验证

- 新机两题 reference audit 均 supported。
- 历史 P18 正确候选在新机重新编译、加载、调用扩展并通过官方正确性。一次独立烟雾评测的 Event speedup 为约 1.119，仅用于验证迁移。
- P18 marked forward 成功采集 muBLAS GEMM，样例 compute throughput 约 97.33%，memory-pipe throughput 约 9.43%。该样例来自历史候选，未送入新搜索。
- benchmark CPU 回归 57 项通过。
- 配置正确外部 checkout 与历史审计 pin 后，框架回归 409 项通过、两项既有 skip、两项 deselect。
- 旧 `test_safe_compare.py` 依赖当前独立 benchmark 不提供的 CUDA 模块，未纳入该次回归。
- 两项 deselect 分别依赖旧 `kernelbench.eval` 和未部署的仓库内 CUDA reference 目录。没有通过修改 benchmark 行为使这些测试通过。
- 新增单测覆盖标记范围、计数解析、异常拒绝、源码关联、失败降级、plan payload 与第二阶段 root 的反馈顺序。

## 结果归档

`experiment.json` 保存配置、源码 pin 和代码 diff，`framework_manifest.json` 固定运行 snapshot。`supervisor.json` 记录进度，`comparison.json` 汇总每题至少一次编译、正确以及 best correct speedup。

每个 task 目录内保存 console、HTTP 请求与响应、两阶段 run JSON、judge 制品和 MCU profiles。请求记录不包含认证 header。最终分析需要确认实际 plan 请求收到 hardware_feedback，再检查后续代码与 Event 结果，避免仅凭采样成功认定优化有效。

实验执行和最终结果由结果目录中的记录为准。
