# MUSA Wiki 复核与下一批知识优先级

日期：2026-12-13。复核目标是确认第一批知识在当前环境的适用性，并利用已有实验的真实失败确定后续内容。本文不把知识来源可信与搜索收益混为一谈。

## 1. 复核结论

第一批 **8 篇知识页可作为当前环境的知识资料使用**，有明确来源和小型实现验证。还没有做“开启 Wiki / 关闭 Wiki”的对照实验，所以不能宣布已提高编译率、正确率或性能。

| 验证项目 | 结果与范围 |
|---|---|
| 来源与版本 | 官方固定 commit / 安装的 SDK 头文件 / 本机观察分开标注；三份关键 torch_musa 文件与安装版本一致 |
| 数据完整性 | 35 个冻结文件哈希、来源摘录、引用、长度及查询审计通过 |
| 基础同步与尾块 | 原有 12/12 整数测试通过 |
| 真实扩展链路 | 通过 KernelBench-MUSA builder 编译、链接、加载；使用实验环境 `musa-phase25-musa` |
| FP32 归约 | 非默认 stream 上 14/14 个小型 row-sum 输入通过，包含零行、零列和多个尾块；最大绝对误差约 `5.72e-6` |
| PyTorch 集成 | C++ 读到的 current stream 与 Python 一致；stream guard 和 Python stream 上下文恢复通过 |
| 设备检查 | `x.device().type() == c10::musa::kMUSA` 编译通过，并拒绝 CPU 输入 |
| half 与错误 API | `force_mcc` 可编译 host half roundtrip；`musaPeekAtLastError` 不清除、`musaGetLastError` 清除的受控测试通过 |

相关文件：

- [知识目录](MUSA_WIKI_BATCH1.md)
- [审计结果](research/musa-wiki-p0/wiki_batch1_audit.json)
- [实测源程序](../knowledge/kernelwiki_musa/evidence/verify_musa_wiki_runtime.py)
- [实测结果](../knowledge/kernelwiki_musa/evidence/wiki_runtime_validation.json)
- [编译日志](../knowledge/kernelwiki_musa/evidence/wiki_runtime_build.log)

新增验证不代表所有实现都正确：当前只有一张 S4000，未验证跨设备切换；FP32 测试规模有限，不能推导任意长归约、其他 dtype 的精度保证，也没有测试上述实现的加速比。

## 2. 复核时已经补好的知识问题

1. **版本必须进入实际返回的正文。** 当前检索返回结构未传递全部版本元数据，因此为每篇知识正文补了当前环境范围，避免模型只拿到脱离版本的建议。
2. **新版文档来源必须说清。** 同步正文明确说明仅引用 SDK 4.3.x 的基础 block barrier 语义，并在 SDK 3.1.0 上做小型验证，没有推导新版 shuffle/其他同步 API 可用。
3. **原始设备字段不能混入推荐。** 本机查询的来源摘录仅保留名称、block 线程上限和共享内存上限；含争议字段的完整原始 JSON 仅作为审计证据保存。
4. **补了可执行的 C++ 设备检查。** 当前版本的 Python `x.is_musa` 不意味着 C++ `at::Tensor::is_musa()` 存在；device guard 页面加入已编译验证的 `c10::musa::kMUSA` 检查。

## 3. 实验指出的真实缺口

依据服务器已有的 `results/discussion-phase-two-20261213` 实验：15 题、75 个候选，56 个编译成功、45 个正确；19 个编译失败、7 个 runtime 失败、4 个 correctness mismatch。只统计两阶段搜索生成的候选，排除 root。此处只用它定位问题，不用于证明 Wiki 效果。

核对这批候选对应的真实 build.log 后发现：

- **13/19 个编译失败**含 `at::Tensor` 缺少 `is_musa()`，分布在 7 道题，包括 L1/P31 的 5 次尝试。部分候选还含其他错误，不能认为只修这一处就一定正确。
- L2/P8 有在 g++ 编译的 `.cpp` 中写 kernel launch 语法导致的失败，另有 `undefined symbol: kb_p8_tail_kernel`，需要准确的 host/device 编译边界、声明与定义知识。
- L2/P75 使用不存在于当前编译上下文的 `CUDART_INF_F`；L2/P20 错用 `acc_type` 的类型别名；L3/P17 遇到 `fmaf` 类型重载错误。
- L2/P20 有 16/64 广播维度不匹配和数值错误；L3/P34 错误假设输入 rank=2，另有输出结构不匹配。这些是语义/shape 问题，单靠硬件参数表无法解决。
- 已正确候选仍可能很慢，例如 L1/P71 best speedup 约 `0.00698x`、L2/P8 约 `0.347x`、L2/P54 约 `0.172x`、L3/P17 约 `0.301x`。这些数值是历史测量，需在同口径实验中复核。重计算、访存、算法和调用路径比继续猜 block 常数更值得分析。

详细证据保存在 [缺口证据 JSON](research/musa-wiki-p0/wiki_gap_evidence.json)，其中包含具体的 build.log 路径、错误行和 run 记录标识。

## 4. 下一批优先收集什么

| 顺序 | 知识内容 | 为什么优先 | 交付与验证方式 |
|---|---|---|---|
| P0-1 | 当前版本 C++ / torch_musa API 小抄：设备判断、guard、stream、dtype dispatch、half/float 转换、数学常量 | 已有 13 个编译失败命中设备 API；其他失败直接命中类型/常量 | 每条附最小可编译片段、头文件和版本；不能仅靠 CUDA 名字替换猜 API |
| P0-2 | host/device 编译与链接规则：`.cpp`/`.mu` 分工、launch 所在编译单元、函数链接一致性 | L2/P8 已有直接证据 | 一个独立编译/链接/执行样例；说明可选合法写法，不冻结候选代码结构 |
| P0-3 | dtype、广播、stride、reduction 与输出结构语义；累加精度、epsilon、NaN/Inf | L2/P20、L3/P34 的错误不是硬件能力问题 | 基于 PyTorch 官方语义 + 小输入差异测试；逐项区分任务语义和性能假设 |
| P1-1 | S4000 可用的矩阵/卷积加速路径：当前 SDK 的 MMA/WMMA 或 vendor 库入口、布局/类型要求 | 慢候选中的大计算量部分不一定适合标量循环手写；潜在性能空间大 | 先确认 mp_22 真正支持的入口，再编译、运行和对比 reference；库调用必须满足 benchmark 的允许范围 |
| P1-2 | 合并访存、向量加载、共享内存复用、归约分工和融合边界 | 可能改善 pointwise/reduction，也可能减少融合算子的中间访存 | 每条有前提与对照 microbenchmark，报告尺寸和 dtype，避免把固定 tile 宣称最佳 |
| P1-3 | 测量与 profiler 方法：时间占比、带宽、kernel 次数、寄存器/共享内存与 occupancy | 目前日志记录 `musa_diagnostics_not_configured`，尚不能准确区分大部分性能瓶颈 | 先核对本机实际可用工具；保留 profiler 结果与操作说明，不把产品峰值当实测 |
| P2 | warp/subgroup、shuffle/mask 的准确语义及资源解释 | 对高效归约和矩阵 kernel 可能很重要，但目前存在冲突 | 当前版本官方说明与设备 microbenchmark 相互印证后再纳入，不能把 warpSize=128 直接等同为 shuffle 范围 |

对于“大增益”要区分：P0 更可能直接改善编译和正确性；矩阵计算/访存/融合更可能改善速度，但实现与验证成本也更高。预计收益均是待检验假设。

## 5. 开启 Wiki 前的两个必要接入检查

第一批知识仍保留 `draft`，可查询、可在显式实验中使用，没有自动注入当前实验。正式开启前有两类基础问题需要处理：

**提示词和检索。** `src/providers/openai_provider.py` 现有 memory 提示词仍包含 `keep the existing extension loader and grounded scaffold unchanged`。若原样用于 full_source 任务，会重新限制模型编辑空间。`DomainWiki` 还主要按题名/源码词汇检索，sigmoid/matmul 等输入未必带出通用 API 页；需要把通用后端知识与算子知识明确组织，而不是扩大正文预算。此处是接入风险，本次没有修改核心搜索代码。

**编译反馈。** 这批 19 个编译失败的 `SearchNode.logs` 中 **0/19 保留了具体编译器 error 行**。真实 build.log 中有 `is_musa` 等原因，但传入搜索的消息主要是构建失败后的 Python traceback 尾部。应保留受限的编译器首要错误，再附少量上下文；不需要把完整日志塞入 prompt。这是反馈实现的问题，Wiki 本身无法修复。

建议顺序：先让现有可靠知识能无编辑限制地到达模型，并恢复具体编译反馈；再用相同题目和预算做 Wiki 关闭/开启对照。与此同时优先补 P0 API 与编译链接知识，之后再做矩阵和访存性能内容。避免重新生成原有实验候选，或将回放修复结果混入历史统计。
