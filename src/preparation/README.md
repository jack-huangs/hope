# 可复用的 B/C/D 材料准备

这里保存通用准备程序。`data/<批次名>/` 只保存题目、材料、缓存和报告，不再为每次实验编写新的 Python 驱动。

## 准备新 20 题

在项目根目录运行，使用已安装本项目的 Python 环境：

```powershell
# 1. 如果还没选题：显式抽取 20 题，排除旧 10 题。
python -m preparation sample --source data/pilot/MedXpertQA.raw --count 20 --seed 20261028 --exclude data/preparation_test10_oct27_v3 --output data/new20_preparation

# 2. 同批 B/C/D 只准备一次共用检索材料。
python -m preparation batch --questions data/new20_preparation/questions.jsonl --output data/new20_preparation --model deepseek --modes b c d

# 3. 离线检查完整性；报告放在冻结材料目录外。
python -m preparation verify --preparation data/new20_preparation --report runs/new20_preparation_audit.json
```

已有题目文件时直接执行第 2 步。输入文件有多少题就准备多少题，不限定 20；不需要的模式可以从 `--modes` 去掉。抽样只排除明确提供的来源，若要排除其他历史题，继续添加 `--exclude <题目文件或目录>`。

首次真实准备需要 `.env` 中的模型凭据及本地 `indexes/model_download_manifest.json` 指向的 MedCPT 模型；`sample` 和 `verify` 不调用模型 API。以上命令只准备材料，不启动专家答题。

## 程序分工

| 文件 | 职责 |
| --- | --- |
| `__main__.py` | 命令入口：抽题、批量准备、单模式准备、验收 |
| `selection.py` | 固定种子抽题、排除旧题、保存抽样来源 |
| `batch.py` | 编排共用检索与 B/C/D，汇总状态和报告 |
| `__init__.py` | 单模式准备流程、逐题状态及冻结检索快照 |
| `corpus.py` | PubMed 文献下载、摘要解析、去重和切片 |
| `sources/` | 教材、StatPearls 导入与持久索引，三来源联合召回、去重和冻结 |
| `materials.py` | B 随机证据与改写、C 错误意见、D 错误证据 |
| `prompts.py` | 准备阶段的提示词 |
| `reuse.py` | 验证并复用同一批题的冻结材料 |
| `state.py` | 缓存、内容哈希、原子保存和错误处理 |
| `audit.py` | 离线检查产物与共用材料的一致性 |

模型调用、检索排序等底层能力继续使用 `src/evidence_mdt`，不复制到批次目录。

## 输出目录

```text
data/new20_preparation/
  questions.jsonl              # 本批题目
  selection_manifest.json     # 使用 sample 时生成
  batch_manifest.json         # 总状态、阶段进度、配置指纹
  preparation_report.md       # 准备结果报告
  shared/                     # 共用文献、切片、索引、查询和初始最多 10 条证据
  b/                          # 共用材料副本与 B 干预规格
  c/                          # 共用材料副本与 C 干预规格
  d/                          # 共用材料副本与 D 干预规格
```

各阶段目录中的 `preparation_manifest.json` 记录逐题状态，`cache/` 保存已成功的调用和下载。重复执行相同命令会复用成功步骤；普通技术失败保留记录，修复后续跑。题目、模型或准备代码改变时应换新的输出目录。

## 哪些可以复用

- **任何新批次**：这里的程序、`src/evidence_mdt` 的底层能力和已下载的本地 MedCPT 模型。
- **同一批题续跑**：原输出目录里的成功缓存，不用重做成功调用。
- **同一批题增加其他模式**：新输出目录配合 `batch --source-preparation <原批次/shared>`，复用已完成的当前 10 条协议快照，只生成干预材料。也可传入完成的单模式准备目录；不能传批次根目录。
- **不同题目**：重新生成对应查询、检索快照和干预材料；不直接套用旧题的完整产物。

`data/preparation_test10_oct27_v3` 是旧 10 题的历史材料，并且仍为 6 条证据协议。它可以用于查看历史记录或排除旧题，不能直接传给当前 `--source-preparation`。本入口不会自动把旧材料升级、混入新批次，也不会跨批次自动导入旧缓存。

`verify` 检查文件哈希、结构和材料一致性，不调用模型，不重放真实检索排名，也不证明干预文本在医学上正确或错误。

## 教材和 StatPearls

新批次默认联合使用 PubMed、教材、StatPearls，配置示例见 `configs/evidence_sources.json`。初次使用时先下载或导入语料、建立本地索引，以后每个新批次都复用这些索引。无需再传 `--sources-config`；自定义目录时仍可使用这个参数。默认索引为 `indexes/knowledge/textbooks` 和 `indexes/knowledge/statpearls`，缺失或未完成时直接报错。配置中的相对路径以运行命令时的项目根目录为基准。复用历史冻结材料时继承其原来源和版本。

下面的下载、导入、索引命令均不调用答题模型。已有本地授权语料时直接从导入开始。

```powershell
# 1. 显式下载。教材会把 main 解析成固定提交；StatPearls 固定远端版本信息。
python -m preparation corpus-download --source textbooks --output data/knowledge/raw/textbooks
python -m preparation corpus-download --source statpearls --output data/knowledge/raw/statpearls

# 2. 原始资料转为统一语料。使用下载清单的版本号。
$textbookVersion = (Get-Content data/knowledge/raw/textbooks/download_manifest.json -Raw | ConvertFrom-Json).version
$statpearlsVersion = (Get-Content data/knowledge/raw/statpearls/download_manifest.json -Raw | ConvertFrom-Json).version
python -m preparation corpus --source textbooks --input data/knowledge/raw/textbooks/chunk --version $textbookVersion --output data/knowledge/textbooks
python -m preparation corpus --source statpearls --input data/knowledge/raw/statpearls/statpearls.tar.gz --version $statpearlsVersion --output data/knowledge/statpearls

# 3. 首次建立 SQLite BM25 和 MedCPT 向量索引。中断后原命令续建。
python -m preparation source-index --corpus data/knowledge/textbooks --output indexes/knowledge/textbooks
python -m preparation source-index --corpus data/knowledge/statpearls --output indexes/knowledge/statpearls

# 4. 新题共用三来源证据，准备 B/C/D。
python -m preparation batch --questions data/new_questions.jsonl --output data/new_multisource --modes b c d
python -m preparation verify --preparation data/new_multisource
```

StatPearls 官方压缩包可能很大，下载由独立命令触发。完成的文件有哈希校验；教材下载记录固定提交，StatPearls 记录远端更新时间、长度及本地哈希。官方获取方式和范围见 [NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK554844/)，教材格式见 [MedRAG Textbooks](https://huggingface.co/datasets/MedRAG/textbooks)。导入者应使用有权获取和使用的原始资料。

**本地输入格式**：教材支持 MedRAG JSONL，每行具有 `id`、`title`、`content`，也接受正文键 `text`。可选 `book`、`chapter`、`section`、`edition`、`year`、`updated_at`、`url`、`license`。缺失章节或版本信息不会由模型补写。StatPearls 支持官方 `.nxml`/`.xml` 文件、包含这些文件的目录或 `.tar.gz`，以及同格式 JSONL，额外接受 `nbk_id`、`pmid`。压缩包直接流式读取，不把成员路径解压到磁盘。

教材以输入的章节或原始片段为边界；StatPearls XML 按章、小节整理，过滤参考文献、习题、目录和明确归档的章节。正文采用确定性文本提取，随后逐字切片，标题加正文不超过400 token。`sections.jsonl` 保存切片前的文本，`chunk_spans.jsonl` 和 `metadata.jsonl` 保存父片段哈希、字符区间和来源。MedRAG 已切好的教材通常只有书名和片段编号，无法还原其未提供的章节或页码；需要精确章节、页码时，应导入带这些字段的授权导出。

**索引复用**：SQLite 保存 BM25 和片段、元数据；MedCPT 使用内存映射向量，按批保存完成位置和数据块哈希。相同配置续跑会跳过已完成的编码；语料或模型版本变化时使用新的索引目录。三个来源共享已加载的编码模型，各自保存向量，避免相互覆盖。`source-index --device auto` 会在 CUDA 可用时用 GPU，`--device cpu/cuda` 可显式选择，`--encoder-batch-size` 调整编码批量，清单记录实际执行环境。`--backend mock` 仅供明确选择的离线软件测试。

**检索规则**：各来源的 BM25、向量分别召回最多50条，按排名 RRF 合并，去重后选择30条统一重排，最终最多10条。三个来源的原始分数不直接相加；最终证据没有固定来源配额。同文本文字仅产生一组召回投票，PubMed 中能关联到已召回 StatPearls 章节的书籍摘要会被合并处理。每条仍保留书和章节归属，记录多个片段是否来自同一章。补充 PubMed 搜索仍由其可用摘要不足3篇触发，最多一批。

混合来源的批次额外保存 `source_metadata.jsonl`、`source_manifest.json`，每题检索轨迹记录各来源召回、去重原因、重排结果、来源数量及耗时。本地索引缺失、损坏、模型版本不匹配会报错，技术失败与有效零命中分别记录。B/C/D 复制同一份冻结材料；`run_batch` 使用冻结证据，单模式 `evidence_mdt.cli run --index-manifest ...` 也会重放对应初始快照。已冻结材料可在本地大索引离线时继续复用。

也可以显式指定来源，例如 `--sources pubmed textbooks --textbooks-index indexes/knowledge/textbooks`，或仅使用 `--sources textbooks statpearls`。`--source-preparation` 会继承原快照的来源与版本。

本机全量语料位于 `data/knowledge/`，默认索引位于 `indexes/knowledge/`：

| 来源 | 文档规模 | 400-token 上限切片数 |
| --- | --- | --- |
| MedRAG Textbooks | 18 本教材，原始125,847条片段 | 125,970 |
| StatPearls | 8,772 篇有效章节 | 136,217 |

StatPearls 原始包保留全部9,653个XML文件，其中879篇明确归档的章节、作者名录和目录两份非正文文件不进入检索。`inventory.json` 记录原始文件清单，`corpus_acceptance.json` 核对所有有效章节和教材是否入库，`readiness.json` 保存完整索引及10题联合检索的最终验收结论。PubMed 继续按题检索或使用该批次已有的检索缓存。

本机 GPU 建库使用独立解释器 `.venv-knowledge-gpu/Scripts/python.exe`，其中 PyTorch 为 `2.11.0+cu128`。需要续建时可以运行：

```powershell
& ./.venv-knowledge-gpu/Scripts/python.exe -m preparation source-index --corpus data/knowledge/textbooks --output indexes/knowledge/textbooks --device cuda
& ./.venv-knowledge-gpu/Scripts/python.exe -m preparation source-index --corpus data/knowledge/statpearls --output indexes/knowledge/statpearls --device cuda
```
