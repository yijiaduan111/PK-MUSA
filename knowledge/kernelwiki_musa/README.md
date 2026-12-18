# MUSA 可检索知识库

此目录保存经过来源核对和限定范围设备测试的 MUSA 知识，直接兼容本项目的 `src.knowledge.domain_wiki.DomainWiki`。当前共 20 篇知识页、27 篇来源页。

适用环境：MTT S4000、编译目标 `mp_22`、MUSA SDK 3.1.0、驱动 2.7.0、PyTorch 2.2.0、torch_musa 1.3.0+81caf0a。`mp22` 是本项目的架构标记，`mp_22` 是编译器参数中的拼写。

## 文件组织

```text
index.yaml               环境、检索条数和长度上限
reviewed_pages.yaml      已复核的 page id 清单，供隔离实验显式选择
catalog.json             全部知识页的结构化目录、正文、来源和证据路径
data/                    现有检索器使用的别名和算子词表
wiki/contracts/          编译、binding、stream、dtype、布局等接口知识
wiki/operators/          归约、softmax、矩阵和向量访存知识
wiki/hardware/           资源、occupancy、event、profiler 知识
sources/                 原始来源的版本、URL、摘录及快照 hash
evidence/                原始文件、测试代码、日志和结果
evidence/review/         本轮复核和独立矩阵测试
corpus.lock.json         内容与证据的 SHA256 清单
```

知识页保持现有 YAML frontmatter + Markdown 格式。每页有稳定 `id`、`type`、`backends`、`architectures`、`sources`、`verification`、`evidence_files`，正文含适用环境和明确边界。新增 `verified_environment` 和 `content_review` 是审计元数据；现有检索器不会自动根据 SDK 版本过滤。

## 如何使用

在 KernelWeaver-MUSA 项目根目录执行：

```python
from src.knowledge.domain_wiki import DomainWiki

wiki = DomainWiki("knowledge/kernelwiki_musa", target_arch="mp22")
rows = wiki.query("WMMA S4000", page_type="kernel", limit=3)
for row in rows:
    print(row["id"], row["content"], row["sources"])
```

`query()` 供人工查询，可看到 draft 内容。自动任务检索 `retrieve(task)` 默认不发送这些 draft 页。隔离实验需要显式传入选中的 id：

```python
import yaml
from src.knowledge.domain_wiki import DomainWiki

with open("knowledge/kernelwiki_musa/reviewed_pages.yaml", encoding="utf-8") as f:
    selected = yaml.safe_load(f)["experimental_page_ids"]
wiki = DomainWiki(
    "knowledge/kernelwiki_musa",
    target_arch="mp22",
    experimental_page_ids=selected,
)
# evidence = wiki.retrieve(task)  # task.backend 必须是 musa
```

这只是知识选择方式，不是完整搜索配置。实际接入前还需修复已记录的提示词编辑限制和编译错误反馈问题；详见项目 `docs/MUSA_WIKI_REVIEW_AND_GAPS.md`。此交付没有启用搜索或修改模型编辑权限。

默认每次至多 3 条、每条正文至多 1800 字符。所有 20 篇正文都在上限内。词法检索不保证每个任务拿到全部相关知识；通用编译知识可能需要在接入时单独选择。

`catalog.json` 可用于人工审阅或其他客户端，`content` 是知识正文，`sources` 是来源页 id；它不替代现有 DomainWiki，也不会被框架自动注入。`sources/` 和完整头文件是溯源材料，不应把其中尚未核验的所有 API 都当成可用建议。

## “已核验”的含义

`content_review: verified_within_documented_scope` 表示正文已对照来源与列出的测试核验。`status: draft` 和 `optimization_validation: not_measured` 表示尚未证明它对 LLM 搜索有正向收益。来源可信、示例能运行和搜索收益是三个不同结论。

本轮核验包括 27 篇来源页的 hash/摘录、29 次当前安装文件与快照的比对（其中 2 个文件跨批重复核对）、11 个上游固定版本文件重新下载比对。设备复测通过 15 个 dtype 用例、14 个 stream/归约用例、12 个向量拷贝用例、6 个原矩阵用例、16 个 CPU/MUSA reference 语义用例，以及 profiler 采集。另有 18 个独立矩阵用例通过，其中 SGEMM 15 个、WMMA 3 个。它们不是 KernelBench 搜索成功率统计。

关键边界：

- `__syncthreads()` 的说明来自官方 SDK 4.3.x 文档；当前 SDK 3.1.0 的归约示例通过测试。这不能扩展成 4.3 全部 API 在 3.1 可用。
- WMMA 只验证单个 32-thread block、16×16×16、row-major FP16 输入和 FP32 输出。不能由此断言 shuffle 宽度、任意 tile 正确，或允许把 FP32 reference 降为 FP16。
- `at::acc_type<T, bool>` 的 bool 在该版本选择 CPU/CUDA 类型表，不能解释为 MUSA 的数值策略。
- muBLAS 示例仅适用于允许库调用的任务，当前映射要求连续 row-major 矩阵。未验证任意 stride、转置输入或 batched GEMM。
- 资源上限和 occupancy 建议不是最优 block 参数；profiler 事件不是带宽、cache 或 occupancy 硬件计数器。

## 验证命令

在项目根目录运行，均不调用 LLM：

```bash
# 离线结构、引用、摘要、内容长度和检索检查；不占 GPU。
python docs/research/musa-wiki-review/audit_review.py
python docs/research/musa-wiki-p0/audit_musa_wiki_batch1.py
python docs/research/musa-wiki-p1/audit_batch2.py

# 可选：重新核对当前安装并复跑设备示例，需要空闲 MUSA GPU。
/root/miniconda3/envs/musa-phase25-musa/bin/python \
  docs/research/musa-wiki-review/verify_review.py
```

重新跑设备测试会在 `docs/research/musa-wiki-review/` 生成新的复核记录；`evidence/review/` 保留本次归档记录，不会被测试自动覆盖。更新知识后应审核差异并重新生成 lock，不能只改 hash 来掩盖不一致。
