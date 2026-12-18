# MUSA Wiki 第一批：有来源、有限定、可检索的基础知识

日期：2026-12-13。

本批已整理 **8 篇知识页、9 篇证据页**，正文不是链接列表，而是可以直接交给模型的简短说明。每篇都附来源、版本、适用范围；涉及本机测试的结论附程序和结果。知识页最长 1053 字符，可完整进入现有 Wiki 检索结果。

适用环境：**MTT S4000 / mp_22、MUSA SDK 3.1.0、PyTorch 2.2.0、torch_musa 1.3.0+81caf0a**。版本条件是人工可见的元数据；当前 DomainWiki 仅自动筛选 backend/architecture，不会自动核对 SDK/torch_musa 版本，接入其他环境前必须核对。

## 本批内容

| 知识页 | 可以直接使用的知识 | 证据 |
|---|---|---|
| [资源查询](../knowledge/kernelwiki_musa/wiki/hardware/device_resources.md) | 查询设备和 kernel 资源限制；本机报告每 block 最多 1024 线程、共享内存 73728 字节。资源上限不等于最佳配置。 | 安装的 SDK 头文件 + 本机查询 |
| [编译与目标](../knowledge/kernelwiki_musa/wiki/contracts/compiler.md) | MCC 支持 `--offload-arch=mp_22`；MUSAExtension 的设备参数键为 `mcc`，host 参数键为 `cxx`。 | SDK 3.1.0 官方手册 + 固定版本 torch_musa 源码 |
| [当前 stream](../knowledge/kernelwiki_musa/wiki/contracts/current_stream.md) | 用输入设备的 `c10::musa::getCurrentMUSAStream`；当前 stream 不一定是 default stream，kernel launch 应保留调用者的 stream 顺序。 | 固定版本官方 MUSAStream.h，与本机一致 |
| [Device guard](../knowledge/kernelwiki_musa/wiki/contracts/device_guard.md) | `c10::musa::MUSAGuard` 选择输入所在设备；区分 device guard 与 stream guard，不能假定设备 0。 | 固定版本官方 MUSAGuard.h，与本机一致 |
| [错误检查](../knowledge/kernelwiki_musa/wiki/contracts/launch_errors.md) | `musaGetLastError` 读取并清除错误，`musaPeekAtLastError` 不清除；launch 成功不代表异步执行和数值结果成功。 | 安装的 SDK runtime 文档 |
| [Host half 编译](../knowledge/kernelwiki_musa/wiki/contracts/host_half.md) | 在该版本扩展工具中，host 源码包含 MUSA half 类型时，可按官方说明使用 `extra_compile_args['cxx']` 中的 `force_mcc`；它不是原始编译器选项。 | 固定版本官方 README + BuildExtension 实现 |
| [Block 同步](../knowledge/kernelwiki_musa/wiki/operators/block_synchronization.md) | 共享内存生产与消费之间正确放置 block barrier；条件分支不能使同一 block 的线程不一致地参加 barrier；不能用它同步不同 block。 | 官方同步说明 + 当前 SDK 上的小型实测 |
| [Sum 尾块](../knowledge/kernelwiki_musa/wiki/operators/reduction_tails.md) | sum 的无效位置填零、屏蔽越界访存，同时保留必要的 barrier 参与；零不能直接推广成其他归约的单位元。 | 明确标注为推导模式 + 12 组整数实测 |

知识页英文正文用于模型检索，本说明中文用于人工浏览。库中保留官方网页/源码快照、摘录行号与 SHA256，后续链接失效仍能检查证据。

## 可信性与实测结果

官方 torch_musa 引用固定到提交 `73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9`，不使用会漂移的主分支链接。其中 `MUSAStream.h`、`MUSAGuard.h`、`musa_extension.py` 与本机安装文件逐字节一致。

同步说明引用的网页是 **SDK 4.3.x**，已明确标注来源版本，仅摘取基础 `__syncthreads` 语义。没有把整个新版文档当成 SDK 3.1.0 的能力清单，也没有收录该页的 shuffle、warp mask 或其他同步变体。

[设备测试程序](../knowledge/kernelwiki_musa/evidence/musa_wiki_probe.mu) 采用 256 线程、共享内存、整数部分和、不使用 shuffle；通过独立 runtime stream 完成复制、launch、回读。长度为 `1,31,32,33,127,128,129,255,256,257,513,1025` 的 **12/12 用例通过**。这只证明该小程序在当前设备上的行为，未覆盖浮点累加精度、PyTorch stream 集成、全部 block 尺寸或所有同步写法。

追加验证：[PyTorch 扩展实测](../knowledge/kernelwiki_musa/evidence/wiki_runtime_validation.json) 使用实验实际使用的 Python 环境和 KernelBench-MUSA builder，完成私有扩展编译、加载及 **14/14 个 FP32 row-sum 用例**，包含空尺寸、尾块和非默认 PyTorch stream；实测最大绝对误差 `5.73e-6` 以下，使用 `atol=2e-5, rtol=1e-5`。同时验证 C++ 当前 stream 与 Python 当前 stream 一致、stream guard 恢复、错误的 peek/read/reset 行为、`force_mcc` 编译 host half，以及 C++ `x.device().type() == c10::musa::kMUSA` 的合法设备检查与 CPU 输入拒绝路径。没有验证多设备切换、大规模归约、其他 dtype 或性能增益。

[离线审计结果](research/musa-wiki-p0/wiki_batch1_audit.json) 已通过：

- 8 篇知识页、9 篇来源页的解析、ID、引用完整性、正文长度检查。
- 35 个冻结文件的 SHA256，以及来源摘录与原文件的逐行核对。
- 8 个主题均可通过关键词检索到对应知识页。
- 显式实验配置可检索 sum 知识；CUDA backend/architecture 被排除。
- 无主题匹配的 sigmoid、matmul 示例返回空，而不是强行提供不相关知识。

尚未收录 `warpSize=128` 与 shuffle 中 32 相关常量的解释、存在冲突的总线宽度、可疑的寄存器/驻留 block 参数，以及未经证实的最佳 block/tile 建议。原始证据中可能含这些字段，不作为本批知识结论。

## 目录与使用

服务器目录：

```text
/root/autodl-tmp/dyj-musa/KernelWeaver-MUSA/
  knowledge/kernelwiki_musa/
    index.yaml
    data/aliases.yaml
    data/operators.yaml
    wiki/{hardware,contracts,operators}/*.md
    sources/*.md
    evidence/...
    corpus.lock.json
  docs/MUSA_WIKI_BATCH1.md
  docs/research/musa-wiki-p0/
    build_musa_wiki_batch1.py
    audit_musa_wiki_batch1.py
    wiki_batch1_audit.json
```

通过现有 `DomainWiki` 可以直接查询正文和来源：

```python
from src.knowledge.domain_wiki import DomainWiki

wiki = DomainWiki("knowledge/kernelwiki_musa", target_arch="mp22")
for item in wiki.query("current stream", limit=3):
    print(item["id"], item["content"], item["sources"])
```

**本次只交付知识库，没有改动搜索配置或自动注入 prompt。** 当前系统将 `active` 用于已经过实验准入的知识，因此这些条目保留 `status: draft`，同时用 `verification` 表达已完成的来源核验/小型设备测试，用 `optimization_validation: not_measured` 表达尚无优化收益实验。`draft` 不表示来源不可信，而是避免把“文档正确”混同为“已证明对搜索有正增益”。

后续做隔离实验时，可使用现有 `experimental_page_ids` 显式选择条目，或先把 `wiki.query()` 返回的正文送入实验。审计脚本包含调用示例。当前格式供 `DomainWiki` 使用，不冒充 CUDA/NVIDIA 来源白名单下的 `PublicKernelWiki` 语料。

所有实现代码仍可编辑。这批知识不引入 anchor、固定 kernel 模板、固定 block/tile 或新的编辑权限约束。

注意：上句描述本批知识的约束，不代表旧框架的 Wiki 注入提示词已完成适配。复核发现 provider 的已有 memory 提示词仍要求保持 scaffold/loader 不变，且按算子名检索时通用 API 页面可能缺失。正式开启前需要处理，详见 [复核与缺口分析](MUSA_WIKI_REVIEW_AND_GAPS.md)。

在项目根目录复查：

```bash
python docs/research/musa-wiki-p0/audit_musa_wiki_batch1.py
```

本次没有升级 SDK，没有修改优化流程，也没有据此宣称编译率、正确率或加速比已经提高。
