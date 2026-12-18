# MUSA Wiki 第二批：接口、数值语义与性能入口

日期：2026-12-13。第二批新增 **12 篇知识页、18 篇来源页**；累计 **20 篇知识页、27 篇来源页**。全部保存在原有 `knowledge/kernelwiki_musa` 中，沿用现有 Wiki 的 Markdown/frontmatter、引用及检索组织方式。正文可直接供模型使用，完整测试和来源快照另外保存。

适用环境：MTT S4000、mp_22、MUSA SDK 3.1.0、PyTorch 2.2.0、torch_musa 1.3.0+81caf0a。运行测试使用项目实验环境 `/root/miniconda3/envs/musa-phase25-musa/bin/python`。

## 已补齐的知识

| 知识页 | 具体内容 | 核验 |
|---|---|---|
| [C++ dtype 与类型别名](../knowledge/kernelwiki_musa/wiki/contracts/cpp_dtype_dispatch.md) | `AT_DISPATCH_FLOATING_TYPES_AND2`；`opmath_type`；`acc_type` 已经是类型，不能追加 `::type` | 官方安装头文件；FP32/FP16/BF16 共 15 个扩展用例 |
| [host/device 编译与链接](../knowledge/kernelwiki_musa/wiki/contracts/separate_compilation.md) | `.cpp` 的 binding 与 `.mu` 的 kernel/launch 分工；跨编译单元声明、定义和 linkage 一致 | 使用现有 benchmark builder，普通 C++ + MCC 编译并加载执行 |
| [数学常量和精度](../knowledge/kernelwiki_musa/wiki/contracts/device_math.md) | `MUSART_INF_F`、`MUSART_NAN_F`、`fmaf` 参数类型、浮点重排的误差边界 | SDK 头文件、PyTorch 2.2 文档；设备常量/FMA 检查 |
| [广播](../knowledge/kernelwiki_musa/wiki/contracts/broadcasting.md) | 从末维对齐；`(C,)` 不代表任意布局下的通道 bias | 官方广播说明；CPU/MUSA 对照 |
| [stride 与 view](../knowledge/kernelwiki_musa/wiki/contracts/strides_views.md) | transpose、expand 的零 stride、contiguous 拷贝、data_ptr 与 offset | 官方文档和安装 API 文档；CPU/MUSA 对照 |
| [归约 contract](../knowledge/kernelwiki_musa/wiki/operators/reduction_contract.md) | axes、keepdim、输出 dtype、int32 sum 返回 int64、不同归约的单位元 | API 文档；CPU/MUSA 对照 |
| [softmax 数值](../knowledge/kernelwiki_musa/wiki/operators/softmax_numerics.md) | 有限输入减最大值的稳定写法；全 `-inf` 的输出不能擅自改成零 | 官方 softmax 定义；CPU/MUSA 大数和特殊值对照。未提供已验证的完整自定义 softmax |
| [muBLAS GEMM](../knowledge/kernelwiki_musa/wiki/operators/mublas_gemm.md) | SGEMM、stream、pointer mode；连续 row-major 矩阵的参数映射 | 当前库头文件；3 组矩阵正确性测试 |
| [S4000 WMMA](../knowledge/kernelwiki_musa/wiki/operators/wmma_mp22.md) | `mtmusa::wmma`、FP16 输入/FP32 累加、16×16×16 tile | 3 组设备测试；生成汇编含 `MMA.161616` |
| [向量访存与尾部](../knowledge/kernelwiki_musa/wiki/operators/vector_load_tails.md) | float4 的实际指针对齐、完整 pack、scalar tail、偏移指针回退 | 对齐/非对齐两类输入，共 12 个用例 |
| [occupancy 与 event](../knowledge/kernelwiki_musa/wiki/hardware/occupancy_events.md) | 查询具体 kernel 的资源与 occupancy；event 计时；上限和推荐值不等于最佳配置 | 两种 occupancy API 返回成功；event 测得正时间间隔 |
| [MUSA profiler](../knowledge/kernelwiki_musa/wiki/hardware/profiler_trace.md) | 显式使用 `torch_musa.profiler`；导出 trace、查看 kernel/同步/调用次数 | 真实 trace 含 GPU kernel 和 MUSA runtime 事件 |

## 两项值得后续实验利用的发现

**矩阵加速入口已经找到并验证。** 当前 SDK 的 `mtmusa::wmma` 可以在 S4000 上编译和运行，生成设备汇编含 `MMA.161616`。测试严格限定于一个 32-thread block、16×16×16、row-major FP16 输入和 FP32 累加；不据此推导通用 warp/shuffle 范围，也不保证任意 tile/矩阵尺寸正确。当前没有测它相对 reference 的加速比。完整矩阵还需要分块、尾块、布局和数值验证。

**GPU profiler 并非不可用。** 本机 `supported_activities()` 返回集合只有 CPU，但显式使用 `torch_musa.profiler.profile(activities=[CPU, MUSA])` 能采集 kernel 和 runtime 事件，表格也包含 MUSA 时间。知识页采用实际验证的导入和调用方式。该 trace 尚未提供带宽、cache miss、硬件 occupancy 等计数器，不把 CPU profiler 或 event 时间冒充这些指标。

## 验证记录

| 测试 | 结果 | 边界 |
|---|---|---|
| C++ 扩展 dtype | 15/15 exact match | 小型 affine 操作；3 种 dtype × 5 个尺寸；不是全部数学 API |
| muBLAS SGEMM | 3/3，通过矩形和方阵 | `(M,N,K)=(3,5,7),(16,16,16),(31,17,33)`；当前示例数据最大误差 0 |
| WMMA | 3/3 | 同一 tile 规格的 3 组输入，当前示例数据最大误差 0；未宣称任意 FP16 数据误差为零 |
| float4/scalar copy | 12/12 | 6 个长度 × 2 个指针偏移；没有测访存加速比 |
| 语义对照 | 16/16 | CPU 和 MUSA 各 8 组 reference 行为；不是 16 个自定义 kernel |
| profiler | 采集成功 | 真实 kernel trace；不含全部硬件计数器 |
| corpus 审计 | 通过 | 哈希、引用、摘录、正文长度、12 个新增主题的检索 |

来源优先采用当前已安装的官方 SDK/torch_musa 文件；PyTorch 语义说明取自官方仓库 `v2.2.0`。每个来源页保留版本、路径/URL、快照、SHA256 和摘录行号。新增知识正文均少于 1800 字符，完整代码位于证据目录。

主要记录：

- [批次审计 JSON](research/musa-wiki-p1/batch2_audit.json)
- [API 测试](../knowledge/kernelwiki_musa/evidence/batch2/api_probe.json)
- [矩阵、访存与计时测试](../knowledge/kernelwiki_musa/evidence/batch2/device_probes.json)
- [语义与 profiler 测试](../knowledge/kernelwiki_musa/evidence/batch2/semantics_profiler.json)
- [WMMA 汇编核对](../knowledge/kernelwiki_musa/evidence/batch2/mma_assembly.json)

## 使用与边界

```python
from src.knowledge.domain_wiki import DomainWiki

wiki = DomainWiki("knowledge/kernelwiki_musa", target_arch="mp22")
for item in wiki.query("WMMA S4000", limit=3):
    print(item["id"], item["content"])
```

在项目目录运行离线审计，不需要调用 LLM 或重新运行 GPU kernel：

```bash
python docs/research/musa-wiki-p1/audit_batch2.py
```

新增内容保持 `status: draft`，表示尚未通过搜索收益的对照实验；来源核验和设备测试由 `verification`、`evidence_files` 独立记录。没有修改搜索配置或启用自动注入，没有变更 benchmark、编辑权限或 SDK。

muBLAS 仅在任务允许库调用时适用；不允许时，可以参考已核验的 WMMA device 入口。测试中的 block、tile 和 occupancy 数字是特定示例的配置或观察，不是全局最优参数。尚未确认的 shuffle 范围、SQMMA 在 mp_22 的可用实现、更复杂 WMMA 布局以及跨任务加速收益继续留待验证。

正式注入前仍需处理上一批复核发现的提示词编辑限制和编译反馈丢失问题，见 [复核与缺口](MUSA_WIKI_REVIEW_AND_GAPS.md)。本次交付的是可查、可引用、带验证范围的知识与示例。
