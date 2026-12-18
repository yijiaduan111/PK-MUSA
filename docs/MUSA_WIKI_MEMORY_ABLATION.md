# 10 题 Wiki / 长期记忆对照实验

准备日期：2026-12-13。对比目标是检查既有多模型讨论、两阶段搜索和 full_source 模式上增加知识与长期经验的效果。

## 题目与分组

保持上次题目顺序，各级保留前 5/3/2 题，避免根据已知成功率选择：

| Level | 保留题目 | 删除题目 |
|---|---|---|
| L1 | P5、P18、P20、P31、P71 | 无 |
| L2 | P8、P20、P54 | P75、P93 |
| L3 | P2、P12 | P17、P34、P35 |

| 组 | 多模型讨论 | 两阶段 | Wiki | 长期经验 |
|---|---|---|---|---|
| `wiki` | 相同的历史同题 portfolio | 3+2 | 开 | 关 |
| `memory` | 相同的历史同题 portfolio | 3+2 | 关 | 开 |
| `wiki_memory` | 相同的历史同题 portfolio | 3+2 | 开 | 开 |

共 30 个任务运行，每个最多 5 次候选尝试，共 150 次。root 评测和 phase-two reroot 校验不计入候选次数，保持旧框架定义。

候选模型保持 `gpt-6-astra`，Responses API，`https://ai.hejuapi.com/v1`，max_tokens=8192，温度=0，保持旧 reasoning 设置。输入种子、Torch/MUSA 环境、benchmark 源码和官方 judge 容差固定为上次配置。

多模型讨论结果来自上次同题的 `gpt-6-astra, claude-opus-5, deepseek-v4-pro` portfolio，生成时没有 Wiki 或长期经验。三组复制同一文件并记录 hash，候选搜索重新执行。这能避免重新讨论造成的附加差异；本实验不检验向讨论模型提供 Wiki 的效果。

## 知识与经验隔离

Wiki 使用核验后的 20 篇知识，通过现有 DomainWiki 检索，最多 3 条/任务、每条最多 1800 字符。预检确认 10 道题都有命中。保持现有流程：Wiki 进入 plan，code 通过计划接收指导；debug 不直接接收 Wiki。实际命中页和 prompt 会归档。

长期经验组分别以空 JSON 库开始，不导入旧实验成功或失败记录。每组有独立 journal，按照相同题目顺序积累；phase1 写入的经验允许 phase2 读取。每次任务前后保存 journal 快照，run.json 记录检索数量，API 请求保留实际正文。第一道题 phase1 没有历史经验，这是本实验的冷启动条件。本实验衡量在线积累的收益，不代表充分训练后的长期记忆上限。

保留短期树上下文。关闭额外 profiler feedback、evidence workflow 和 local tuning，避免新增混杂变量。全文编辑权限不变；仅修复启用 Wiki 时旧提示词重新冻结 scaffold 的分支，补了专项回归测试。既有编译错误摘要提取未修改，仍可能限制修复效率。

## 执行与结果

当前只有 1 张空闲 S4000。串行运行一个 worker，任务之间轮换三组顺序，降低固定组序与时间的关联；每组内部题目顺序相同。启动新任务前检查 GPU，发现外部进程时停调度，不抢占。框架和知识快照固定，正在开发的代码不会改变已启动实验。

结果根目录：

```text
/root/autodl-tmp/dyj-musa/results/wiki-memory-ablation-20261213/
  experiment.json             设计、题目、配置和来源
  preflight.json              API、源码 pin、检索和组开关检查
  framework_snapshot/         本次代码、配置、Wiki 快照
  framework_manifest.json     快照 hash
  shared_deliberation/         三组共用的讨论结果
  supervisor.json             当前进程和完成任务
  comparison.json             三组及历史基线的宏观指标
  wiki/tasks/L*/               Wiki 组原始轨迹、请求和评测
  memory/tasks/L*/             经验组原始轨迹、请求和评测
  memory/memory/               独立长期经验库
  wiki_memory/tasks/L*/        联合组原始轨迹、请求和评测
  wiki_memory/memory/          独立长期经验库
```

代码入口：`/root/autodl-tmp/dyj-musa/experiments/wiki-memory-20261213/run_experiment.py`。

报告包括题目级 Compile Rate、Correct Rate、Success@5、Fast1@5、solved tasks 上的 Geomean/Median/Mean/Best Speedup、First Correct、Refine Gain，并保留候选级失败分布。尚未完成的题目会使当前指标低估最终结果，必须结合完成数解读。First Correct 当前按实际生成候选顺序统计；若 API 错误消耗尝试但没产生候选，需结合原始轨迹核对 attempt index。

上次同题结果作为历史无 Wiki/长期经验基线展示；没有新增第四个付费实验组，因此历史比较存在时间差，三组之间的结果更可比。

## 启动验证

- 三组开关、10 题源码 hash、Wiki 完整性和检索预检通过。
- API 最小请求通过，使用原有服务凭据，不写入实验清单。
- 本次提示词、长期经验、讨论与两阶段等专项回归：59 项通过。
- 另有 5 项既有 fixture 相关测试未纳入通过数：包括要求存在框架内 CUDA Benchmark 目录的测试，以及要求 benchmark Git HEAD 的 CLI 测试。当前 benchmark 使用已钉住的源码 hash 模式；本次通过真实 inventory/pin 预检核对该路径。没有为通过测试修改 benchmark 或伪造 Git HEAD。

实验不自动重置失败任务的预算。部分运行或 API 故障会留下状态与日志，人工判断后再继续，避免把重试当作额外免费候选。
