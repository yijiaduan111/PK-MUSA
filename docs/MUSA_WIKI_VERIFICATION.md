# MUSA Wiki 核验与可用格式

2026-12-13。本次复核范围是前两批全部 20 篇知识页和 27 篇来源页。结论：现有正文的主要 API、布局映射和测试结果得到证据支持；进一步明确了版本与数值精度边界，整理为现有 DomainWiki 能直接读取的格式。结论仅在正文标明的环境和测试范围内成立。

## 核验结果

| 检查 | 结果 | 意义 |
|---|---|---|
| 27 篇来源页 | 快照 hash、原始快照和摘录一致 | 能追溯正文来源 |
| 当前安装文件 | 29 次比对全部一致，涉及 27 个不同文件 | SDK/torch/torch_musa 快照匹配本机；跨批 stream/guard 各重复一次 |
| 固定版本上游源码 | 11/11 重新下载 hash 一致 | 官方 PyTorch 与 torch_musa 引用没有被替换 |
| C++ dtype 与编译示例 | 15/15 复测通过 | FP32/FP16/BF16、空输入与尾部；不是全部 API 验证 |
| stream、guard 与 FP32 归约 | 14/14 复测通过 | 包含非默认 stream、空维度和尾块；CPU 输入拒绝、错误状态读取也通过 |
| float4/scalar 访存 | 12/12 复测通过 | 对齐及偏移指针、尾部处理 |
| 原矩阵示例 | 6/6 复测通过 | 3 个 SGEMM，3 个 WMMA |
| 新增独立矩阵验证 | 18/18 通过 | 15 个 SGEMM，3 个 WMMA；非二进制精确小数、NaN 输出哨兵、FP64 参考累加 |
| reference 语义 | 16/16 复测通过 | CPU 与 MUSA 的广播、stride、sum dtype/shape、softmax；不是 16 个自定义 kernel |
| profiler | 再次采集到 GPU kernel 事件 | 显式 MUSA activity 可用；不证明硬件计数器可用 |

新矩阵验证使用 `atol=2e-5, rtol=2e-4`。SGEMM 最大绝对误差约 `5.02e-7`，WMMA 约 `5.96e-8`。WMMA 的参考结果使用实际存入设备的 FP16 数据，避免把量化误差错误归于矩阵指令；这一点不允许 benchmark 的 FP32 算子擅自降精度。

原始证据保持不变，新证据位于 `knowledge/kernelwiki_musa/evidence/review/`，复现脚本位于 `docs/research/musa-wiki-review/`。

## 本次澄清和整理

1. `at::acc_type<T, bool>` 的 bool 在当前头文件中选择 CPU/CUDA 类型表，不能解释成 MUSA 硬件模式或调优参数。知识页现在直接写明这一点。
2. WMMA 结论限定为单个 32-thread block、16×16×16、row-major、FP16 输入和 FP32 输出。没有推导 warp/shuffle 范围，也没有声称任意 GEMM 已可用。
3. barrier 的文字来源是 SDK 4.3.x 官方说明，本机 SDK 3.1.0 仅验证了所列归约示例。没有混用其他 4.3 API。
4. 所有知识页统一记录复核日期、验证环境、来源和证据；保留现有 frontmatter 与 Markdown 组织方式。`reproducibility` 与已有设备验证记录对齐。
5. 新增 `catalog.json`，包含 20 页结构化信息和正文；新增 `reviewed_pages.yaml`，列出可供隔离实验显式选择的 id；新增知识库 README，说明查询、选择和审计方法。
6. 继续保留 `status: draft` 和 `optimization_validation: not_measured`。前者不表示来源未核验，而是遵循现有检索器的搜索收益准入流程；默认不会自动进入 prompt。

## 已整理的位置

服务器项目根目录：`/root/autodl-tmp/dyj-musa/KernelWeaver-MUSA`。

- [使用说明](../knowledge/kernelwiki_musa/README.md)
- [结构化目录](../knowledge/kernelwiki_musa/catalog.json)
- [隔离实验知识页清单](../knowledge/kernelwiki_musa/reviewed_pages.yaml)
- [核验结果](../knowledge/kernelwiki_musa/evidence/review/review_results.json)
- [上游重取结果](../knowledge/kernelwiki_musa/evidence/review/public_recheck.json)
- [独立矩阵结果](../knowledge/kernelwiki_musa/evidence/review/matrix_cases.json)
- [离线格式审计](research/musa-wiki-review/review_audit.json)

## 接入边界

本次只整理知识和证据，没有改变搜索 pipeline、提示词、benchmark、编辑权限或 SDK，也没有运行付费 LLM 实验。结构化目录可以直接阅读或由客户端加载；现有框架继续用 DomainWiki 读取同一组 Markdown。

现有检索器只按 backend/architecture 做硬过滤，尚不自动检查 SDK 版本，也不保证每道题取到所有相关通用知识。这些是后续接入时要处理的检索问题，不能靠把知识页标成 active 来掩盖。

搜索收益还需单独测量。已知的编译反馈丢失和提示词恢复编辑限制问题仍记录于 [MUSA_WIKI_REVIEW_AND_GAPS.md](MUSA_WIKI_REVIEW_AND_GAPS.md)。
