# 340B 预训练数据配方与下载目录

> 更新日期：2026-07-15。这里的“许可证”是工程筛选提示，不是法律意见。数据集仓库的许可证通常只覆盖数据集的整理、元数据或发布形式，并不会自动覆盖每一篇网页、论文、代码或图书的底层版权。正式训练前必须由数据治理/法务团队复核实际下载版本、用途、部署地区和模型发布方式。

本目录与以下机器可读文件配套：

- `340b_data_recipe.json`：两套训练预算、采样权重、Megatron 输出前缀、官方入口和质量门禁。
- `simulate_340b_data_recipe.py`：校验权重、计算 Token/Step、模拟采样，以及生成 Megatron `--data-path` 参数。

## 1. 先决定训练预算

340B 模型不存在唯一正确的数据量。当前训练脚本原始默认值是 GPT-3 风格的 300B Token；现代计算最优规划通常会把约 20 Token/参数作为起点，因此 340B 对应约 6.8T Token。这个比例来自 [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)，但实际最优值仍取决于总算力、推理预算、数据质量、重复次数和目标语言。

| 配方 | 训练 Token | 4096 长度样本 | GBS=1024 的优化器步数 | Token/参数 | 用途 |
|---|---:|---:|---:|---:|---|
| `legacy_300b` | 300B | 73,242,188 | 71,526 | 0.88 | 脚本联调、复刻早期超大模型训练比例、预算受限实验 |
| `compute_optimal_6p8t` | 6.8T | 1,660,156,250 | 1,621,247 | 19.97 | 现代完整预训练的规划起点 |

6.8T Token 若全部唯一存成 Megatron Token ID：50K 词表通常可用 `uint16`，仅 `.bin` 就约 13.6TB；100K+ 多语词表通常需要 `uint32`，约 27.2TB。加上原始压缩包、规范化 JSONL、多个处理阶段、索引、校验缓存和备份，实际数据区建议至少规划 50–150TB，并将原始区、工作区、最终只读区分开。

## 2. 预训练真正需要的数据形态

原始下载文件不能直接送入 `pretrain_gpt.py`。最终至少需要：

1. 文档级 JSONL，每行一个对象，最低字段为 `{"text": "..."}`。
2. 每个文档的来源、版本、语言、许可键、内容哈希、质量分、PII/去重/去污染标记保存在主清单中。
3. 使用最终训练 Tokenizer 运行 `tools/preprocess_data.py`，得到 `PREFIX_text_document.bin` 和 `PREFIX_text_document.idx`。
4. 通过 `--data-path weight prefix ...` 混合多个 IndexedDataset。
5. 在 512 GPU 作业前，离线运行 `tools/prepare_cache.py` 和 `tools/build_sequences_per_dataset.py`，避免所有 GPU 等待 Rank 0 建索引。

规范化文档推荐字段：

```json
{
  "text": "normalized document text",
  "source_dataset": "fineweb_edu",
  "source_id": "stable upstream id",
  "source_url_or_locator": "https://... or archive key",
  "snapshot_or_revision": "dataset revision/date",
  "language": "zho_Hans",
  "license_or_terms_key": "odc-by-1.0+commoncrawl-tou",
  "content_hash": "sha256:...",
  "quality_score": 4.2,
  "pii_flags": [],
  "dedup_cluster_id": "...",
  "decontamination_flags": []
}
```

Megatron 只要求 `text`，但其余字段是审计、删除请求、数据回滚和模型卡所必需的；可保存在独立 Parquet/JSONL manifest 中，不必写进 `.bin`。

## 3. 推荐的 340B 主配方

默认目标是英语为主、中文增强、覆盖多语、代码、数学和科学。下面的权重已经写入 `340b_data_recipe.json`。

| 数据集 | 领域/语言 | 300B 权重 | 6.8T 权重 | 官方下载入口 | 访问与许可重点 |
|---|---|---:|---:|---|---|
| FineWeb | 英文通用网页 | 32% | 45.5% | [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | ODC-By 1.0 + Common Crawl 条款；约 18.5T Token |
| FineWeb-Edu | 英文教育网页 | 15% | 18% | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By；1.3T 高教育分版本，和 FineWeb 有意重叠，相当于质量上采样 |
| FineWeb2 Chinese | 简/繁中文网页 | 8% | 10% | [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | ODC-By；只下载需要的 language-script config，排除官方 test split |
| FineWeb2 Multilingual | 目标多语网页 | 7% | 8% | [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | 不要对 1000+ 语言平均采样；先定义产品语言并做温度采样 |
| CCI3-HQ | 高质量中文网页 | 5% | 3% | [BAAI/CCI3-HQ](https://huggingface.co/datasets/BAAI/CCI3-HQ) | 约 500GB；需登录、填表并接受使用协议；与 FineWeb2 中文交叉去重 |
| The Stack v2 permissive slice | 代码 | 10% | 9% | [bigcode/the-stack-v2](https://huggingface.co/datasets/bigcode/the-stack-v2) | 只使用经复核的 permissive allowlist；按文件/仓库保存许可证与归属；通过 Software Heritage 回填 |
| peS2o | 开放科学论文 | 4% | 1.5% | [allenai/peS2o](https://huggingface.co/datasets/allenai/peS2o) | ODC-By；优先最新版本，保留其时间切分，不再重复加入同一 S2ORC 文档 |
| Wikipedia 多语 | 百科 | 5% | 1% | [Wikimedia Dumps](https://dumps.wikimedia.org/backup-index.html) | CC BY-SA/GFDL；保留页面、修订、URL 和 attribution manifest |
| Stack Exchange | 技术问答 | 2% | 0.5% | [历史官方数据转存](https://archive.org/details/stackexchange)、[当前条款](https://stackoverflow.com/legal/terms-of-service/public) | 不抓站；不同日期内容适用 CC BY-SA 2.5/3.0/4.0，必须保留作者与链接 |
| Gutenberg + Wikisource | 开放图书 | 2% | 0.5% | [Gutenberg Robot Access](https://www.gutenberg.org/policy/robot_access.html)、[Wikimedia Dumps](https://dumps.wikimedia.org/backup-index.html) | Gutenberg 必须逐书核对部署地版权状态；遵守商标/再发布条款；Wikisource 为 CC BY-SA/GFDL |
| FineMath | 数学教育网页 | 4% | 1% | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | ODC-By；3+ 约 34B、InfiWebMath 3+ 约 20.5B；高分 4+ 更适合后期 annealing |
| Proof-Pile-2 | 数学、证明、代码 | 2% | 0.5% | [EleutherAI/proof-pile-2](https://huggingface.co/datasets/EleutherAI/proof-pile-2) | 复合许可证；与 FineMath/OpenWebMath/arXiv/代码组件交叉去重 |
| PubMed + PMC OA | 生物医学 | 2% | 0.5% | [PubMed Baseline](https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/)、[PMC OA Bulk](https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_bulk/) | 只能用官方批量服务；PubMed 与 PMC 都需逐记录/逐文章许可处理 |
| Cosmopedia | 合成教材/文章 | 1% | 0.5% | [HuggingFaceTB/cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | Apache-2.0 发布；约 25B Token；检查生成模型/seed 条款与合成风格坍缩 |
| Open Government/Legal | 政府、法规 | 1% | 0.5% | [GovInfo Bulk Data](https://www.govinfo.gov/bulkdata)、[EUR-Lex](https://eur-lex.europa.eu/) | 仅使用明确 public-domain/CC0/open-reuse 的司法辖区和集合；第三方附件需排除 |

### 为什么 6.8T 配方里的百科、图书、数学比例反而更低

这些高质量集合的唯一 Token 数远小于 6.8T。把 Wikipedia 或 10B 级数学集配到 5% 会重复几十次，增加记忆、过拟合和 benchmark 泄漏风险。6.8T 配方以大规模清洗网页承担主体，再把小集合控制在约 0.5–1.5%，或者在最后 5–10% 训练阶段做质量 annealing。

## 4. 更完整的数据集下载目录

状态含义：**主配方**＝本配方直接使用；**替代**＝可以替换主网页源，但不应未经交叉去重就叠加；**可选**＝适合特定领域；**受限**＝需额外协议、逐项许可或只适合研究；**不建议**＝不可审计、法律风险高、过时或并未公开。

### 4.1 通用网页与多语网页

| 数据集 | 规模/语言 | 状态 | 官方入口 | 许可/使用说明 |
|---|---|---|---|---|
| Common Crawl WARC | PB 级，多语 | 原始源 | [Get Started](https://commoncrawl.org/get-started) | 不是可直接训练的数据集；需自行抽取、过滤、PII、去重和治理 |
| FineWeb | 18.5T+ Token，英文 | 主配方 | [下载](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | ODC-By + Common Crawl ToU |
| FineWeb-Edu | 1.3T/5.4T，英文教育 | 主配方 | [下载](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By；明确记录 score/config |
| FineWeb2 | 20.2TB、1000+ 语言 | 主配方 | [下载](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | ODC-By；按 language-script 下载 |
| DCLM-Baseline 1.0 | 4T Token，英文 | 替代 | [下载](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | CC BY 4.0 页面标记，但数据卡称研究 baseline；生产使用需复核其范围与 Common Crawl 来源条款 |
| Dolma / Dolma 3 | 多源、万亿级，英文为主 | 替代/可选 | [AI2 官方文档](https://docs.allenai.org/training_data/dolma) | ODC-By；使用具体版本的数据卡和 mix manifest |
| Falcon RefinedWeb | 500–650B Token 公共部分，英文 | 替代 | [下载](https://huggingface.co/datasets/tiiuae/falcon-refinedweb) | ODC-By + Common Crawl ToU |
| RedPajama-Data v2 | 多 Common Crawl dump | 替代 | [官方仓库](https://github.com/togethercomputer/RedPajama-Data) | 代码许可和网页内容权利分开；需自行质量过滤 |
| SlimPajama-627B | 627B Token，英文复合 | 替代 | [下载](https://huggingface.co/datasets/cerebras/SlimPajama-627B) | 多源复合；必须沿用各组件许可与 attribution |
| C4 | 英文网页 | 旧替代 | [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/c4) | 经典基线但较旧；Common Crawl 来源权利仍需处理 |
| mC4 | 101 种语言 | 旧替代 | [TFDS C4 multilingual](https://www.tensorflow.org/datasets/catalog/c4#c4multilingual) | 较旧且语言质量不均；适合对照，不建议作为 2026 主语料 |
| OSCAR / mOSCAR | 多语 Common Crawl | 替代 | [OSCAR 文档](https://oscar-project.github.io/documentation/) | 版本间许可证/访问方式不同；mOSCAR 数据卡标注 CC BY 4.0 |
| HPLT 2/3 | 数十 TB、数百语言 | 替代 | [HPLT 数据目录](https://hplt-project.org/datasets/v2.0) | HPLT v2 packaging 标注 CC0；仍需检查网页来源与当前 v3 页面 |
| CulturaX | 16TB、167 语言 | 替代 | [下载](https://huggingface.co/datasets/uonlp/CulturaX) | 需登录接受条件；与 mC4/OSCAR/FineWeb2 高度重叠 |
| CC-100 | 100+ 语言 | 旧替代 | [官方文件目录](https://data.statmt.org/cc-100/) | 较旧；来源和许可需自行审计 |
| ROOTS | 1.6TB、46 语言、复合 | 可选 | [BigScience Data](https://huggingface.co/bigscience-data) | 每个子集许可不同；治理文档较完整，但不能用一个总许可概括 |
| MADLAD-400 | 419 语言 | 可选 | [下载](https://huggingface.co/datasets/allenai/MADLAD-400) | 适合长尾语言；逐版本复核数据卡及来源条款 |
| Nemotron-CC v2/v2.1 | 9T+ 量级英文网页系列 | 受限替代 | [NVIDIA 数据集](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1) | 需要接受 NVIDIA Data Access Agreement；包含有机、翻译和合成网页文本 |
| CCI4.0-M2 Base | 中英复合、TB 级 | 受限替代 | [下载](https://huggingface.co/datasets/BAAI/CCI4.0-M2-Base-v1) | 需接受 BAAI 使用协议；内部已经包含网页、代码、数学、图书、Wiki 等，不能再盲目叠加 |

### 4.2 中文专项

| 数据集 | 规模 | 状态 | 官方入口 | 许可/使用说明 |
|---|---:|---|---|---|
| CCI3-HQ | 约 500GB | 主配方 | [BAAI/CCI3-HQ](https://huggingface.co/datasets/BAAI/CCI3-HQ) | Gated，需接受使用协议 |
| CCI4.0-M2 | TB 级中英复合 | 受限替代 | [BAAI/CCI4.0-M2-Base-v1](https://huggingface.co/datasets/BAAI/CCI4.0-M2-Base-v1) | Gated；不要和其内部来源重复计权 |
| FineWeb2 `zho_Hans/zho_Hant` | 大规模中文网页 | 主配方 | [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | ODC-By；中文专用规则仍需二次过滤 |
| HPLT Chinese | 大规模中文网页 | 替代 | [HPLT](https://hplt-project.org/datasets/v2.0) | 选择 cleaned Chinese config；和 FineWeb2/CCI 交叉去重 |
| SkyPile-150B | 150B Token | 受限/可选 | [Skywork/SkyPile-150B](https://huggingface.co/datasets/Skywork/SkyPile-150B) | Skywork Community License，不应假定等同 Apache/CC |
| MAP-CC | 约 800B Token | 非商业研究 | [m-a-p/MAP-CC](https://huggingface.co/datasets/m-a-p/MAP-CC) | CC BY-NC-ND 4.0；不适合未获额外授权的商业模型 |
| CLUECorpus2020 | 约 100GB 原始中文 | 可选/旧 | [官方仓库](https://github.com/CLUEbenchmark/CLUECorpus2020) | 下载与许可状态需按仓库当前说明复核；规模不足以单独承担 340B 训练 |
| WanJuan 1.0 | 多领域中文/多模态 | 可选 | [OpenDataLab/WanJuan1.0](https://github.com/opendatalab/WanJuan1.0) | 按具体 NLP 子集和发布条款筛选，不要混入图像/音视频描述任务数据 |

### 4.3 百科、图书、问答与科学

| 数据集 | 内容 | 状态 | 官方下载 | 关键限制 |
|---|---|---|---|---|
| Wikipedia/Wikibooks/Wikisource | 百科、教材、开放图书 | 主配方 | [Wikimedia Dumps](https://dumps.wikimedia.org/backup-index.html) | CC BY-SA/GFDL；必须保留 attribution 和修订信息 |
| Project Gutenberg | 电子书 | 主配方 | [Robot Access](https://www.gutenberg.org/policy/robot_access.html) | 只能用镜像/harvest；逐书核对版权地位和商标条款 |
| PG-19 | 1919 年前出版长篇图书 | 可选/研究 | [TFDS PG-19](https://www.tensorflow.org/datasets/catalog/pg19) | 来源为 Gutenberg；沿用逐书权利核对 |
| Stack Exchange Dump | 技术/专业问答 | 主配方 | [Internet Archive 历史转存](https://archive.org/details/stackexchange) | CC BY-SA，作者/帖子/URL attribution 不可丢失；当前 dump 获取政策可能变化 |
| peS2o | 清洗后的开放科学论文 | 主配方 | [allenai/peS2o](https://huggingface.co/datasets/allenai/peS2o) | ODC-By；推荐优于直接使用未筛选 S2ORC/arXiv |
| S2ORC | 学术论文语料 | 可选 | [AllenAI S2ORC](https://github.com/allenai/s2orc) | 开放状态和全文许可逐论文不同；和 peS2o 重叠 |
| arXiv Bulk | PDF/TeX 源文件 | 高风险可选 | [arXiv S3](https://info.arxiv.org/help/bulk_data_s3.html) | Requester Pays；默认 arXiv license 只授权 arXiv 分发，不代表你可再分发/训练；必须按 OAI metadata 做许可 allowlist |
| PubMed Baseline | 书目与摘要 | 主配方组件 | [FTP](https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/) | 摘要可能受出版商版权保护；遵循 NLM 条款与免责声明 |
| PMC Open Access Subset | 开放全文 | 主配方组件 | [OA Bulk](https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_bulk/) | 只能走官方 FTP/OAI/Cloud；按 article-level license allowlist |
| GDELT 2.1 | 全球新闻元数据/文本索引 | 可选 | [官方数据](https://www.gdeltproject.org/data.html) | 新闻正文通常仍受出版商版权保护；更适合元数据/事件建模而非直接全文训练 |
| GovInfo | 美国政府文档 | 主配方组件 | [Bulk Data](https://www.govinfo.gov/bulkdata) | 多数美国联邦政府作品为公有领域，但第三方材料和标识仍需排除 |
| EUR-Lex/CELLAR | 欧盟法律与公报 | 可选 | [EUR-Lex](https://eur-lex.europa.eu/content/help/data-reuse/reuse-contents-eurlex-details.html) | 遵守 EU reuse notice；保留 CELEX ID、语言、版本和来源 |

### 4.4 数学、代码与合成数据

| 数据集 | 内容/规模 | 状态 | 官方下载 | 关键限制 |
|---|---|---|---|---|
| FineMath | 34B + 20.5B 数学 Token | 主配方 | [下载](https://huggingface.co/datasets/HuggingFaceTB/finemath) | ODC-By；注意两个来源的重叠和 config |
| OpenWebMath | 14.7B Token | 可选 | [下载](https://huggingface.co/datasets/open-web-math/open-web-math) | ODC-By；FineMath 已召回其中 URL，需交叉去重 |
| Proof-Pile-2 | 数学、arXiv、形式证明、代码 | 主配方 | [下载](https://huggingface.co/datasets/EleutherAI/proof-pile-2) | 复合许可；按组件治理 |
| Nemotron-CC-Math v1 | 133B Token | 受限可选 | [下载](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1) | NVIDIA 数据协议；还可能涉及生成模型许可要求 |
| AutoMathText | 数学/科学网页和论文 | 可选 | [下载](https://huggingface.co/datasets/math-ai/AutoMathText) | 多源复合；检查与 arXiv/OpenWebMath 重叠 |
| The Stack v2 | 67.5TB、600+ 编程语言 | 主配方 | [下载/回填说明](https://huggingface.co/datasets/bigcode/the-stack-v2) | 许可逐文件；默认只使用 permissive allowlist 并保留归属；做 secret/PII 扫描 |
| The Stack v1 | 旧版代码集 | 旧替代 | [下载](https://huggingface.co/datasets/bigcode/the-stack) | 逐仓库许可；与 v2 大量重叠，不应同时使用 |
| StarCoderData | 80+ 语言、约 1T Token 训练混合 | 旧替代 | [下载](https://huggingface.co/datasets/bigcode/starcoderdata) | 复合数据和多许可证；与 Stack 系列重叠 |
| CodeParrot GitHub Code | GitHub 代码 | 旧替代 | [下载](https://huggingface.co/datasets/codeparrot/github-code) | 较旧；许可、secret、vendored code 与删除请求治理不足时不要用于生产 |
| Software Heritage Graph | 代码归档与 provenance | 基础设施 | [官方数据集文档](https://docs.softwareheritage.org/devel/swh-dataset/graph/dataset.html) | 它提供归档，不替代原代码许可证；适合 The Stack v2 回填 |
| Cosmopedia | 25B 合成教育 Token | 主配方 | [下载](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | Apache-2.0 发布；保持低比例并检测生成模板重复 |
| DOLMino Mix | 网页、论文、合成/指令等 | 可选 | [下载](https://huggingface.co/datasets/allenai/dolmino-mix-1124) | ODC-By；内部来源与 FineWeb/peS2o 等重叠，不能当独立新语料直接叠加 |
| Nemotron Specialized | STEM/逻辑/合成知识 | 受限可选 | [下载](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.2) | 具体子集为 CC BY 或其他条款；记录生成模型与版本 |

### 4.5 不建议或无法复现的数据

| 数据集/来源 | 结论 | 原因 |
|---|---|---|
| Books3 | 不使用 | 大规模版权争议，缺少可接受的逐书授权链；不要从非官方镜像下载 |
| The Pile 全量 | 仅做历史对照 | 22 个组件许可各异，包含 Books3 等高风险组件；若需要，逐组件重新构建而非整包使用 |
| Pushshift Reddit 历史 dump | 默认不使用 | 访问、平台条款、删除请求、PII 和用户预期风险高；需要单独协议和删除同步机制 |
| OpenSubtitles | 默认不用于商业基础模型 | 影视字幕版权链复杂；OPUS 可访问不等于获得训练/商业使用许可 |
| CC-News/RealNews 全文 | 默认不使用 | 新闻正文版权与再使用限制复杂；除非获得出版商许可 |
| GPT-3 WebText2 精确语料 | 无法复现 | 未公开完整数据与精确过滤结果 |
| Gopher/MassiveText、PaLM、Llama 1/2/3 精确训练集 | 无法下载 | 官方没有发布完整训练语料；论文中的来源比例不是下载授权 |
| “抓整个 GitHub/arXiv/PMC/Stack Overflow” | 不允许作为配方 | 绕过官方批量服务、许可过滤、归属和删除机制，不具备可审计性 |

## 5. 下载方式

Hugging Face 数据集先登录并锁定 revision；不要直接无版本地下载 10TB 级仓库：

```bash
hf auth login

hf download HuggingFaceFW/fineweb \
  --repo-type dataset \
  --revision <frozen-commit-or-tag> \
  --include '<required-subset-or-shards>' \
  --local-dir /shared/raw/fineweb
```

每次下载都生成 manifest，至少记录：仓库、commit/tag、文件名、字节数、SHA-256、下载时间、上游数据卡快照、许可/协议快照和操作人。Gated 数据不得把访问 Token 写进脚本或日志。

直接下载类数据优先使用官方 manifest/checksum：

```bash
# Wikimedia：遵守每 IP 并发限制，只获取选定语言 pages/content dump。
wget -c https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2

# PubMed：FTP 必须使用 binary mode；年度 baseline 后按顺序应用 daily updates。
wget -c -r -np https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/

# arXiv：Requester Pays；仅在许可 allowlist 已定义后获取需要的 source shards。
aws s3 cp --request-payer requester s3://arxiv/src/arXiv_src_manifest.xml .
```

## 6. 清洗与验收门禁

推荐顺序不能交换：

1. 冻结上游版本、协议和文件校验和。
2. 解析为文档；保留标题、代码结构、Markdown/LaTeX 和来源元数据。
3. Unicode/编码规范化，去模板、导航、广告、重复页眉页脚。
4. 语言/脚本识别；对中文做乱码、繁简、标点和异常分词检查。
5. 许可证/访问 allowlist；无法确定的文档进入隔离区，而不是默认保留。
6. 删除 secrets、凭证、高风险 PII、恶意代码、垃圾、SEO、成人和政策禁止内容。
7. 每个来源内部 exact + MinHash/LSH near-dedup。
8. 所有来源合并后的 cross-source dedup；优先保留许可更清楚、质量更高、元数据更完整的版本。
9. 使用冻结的 benchmark registry 做文档级和 span/ngram 去污染；训练/验证/测试必须按文档 ID 分割。
10. 用最终 Tokenizer 统计 fertility、未知/byte fallback、长文截断率和各语言 Token 占比。
11. 转换为 Megatron `.bin/.idx`，生成 token/document/quality/license 审计报表。
12. 先用 1–7B proxy 模型跑数据 ablation，再允许进入 340B 正式训练。

[Deduplicating Training Data Makes Language Models Better](https://github.com/google-research/deduplicate-text-datasets) 给出了去重的实证与参考实现。跨数据集去重尤其重要：FineWeb、FineWeb-Edu、FineMath、OpenWebMath、DCLM、RefinedWeb 等都来自 Common Crawl，直接相加并不等于获得等量的新数据。

## 7. 转换成 Megatron IndexedDataset

依赖和 GPU/CUDA 相关工作应在 Megatron CI 容器中进行。将每个来源先规范化成一个或多个 JSONL，再执行：

```bash
python tools/preprocess_data.py \
  --input /shared/normalized/fineweb_edu.jsonl \
  --json-keys text \
  --output-prefix /shared/data/indexed/fineweb_edu \
  --tokenizer-type GPT2BPETokenizer \
  --vocab-file /shared/tokenizer/gpt2-vocab.json \
  --merge-file /shared/tokenizer/gpt2-merges.txt \
  --workers 64 \
  --partitions 8 \
  --append-eod
```

输出前缀将是 `/shared/data/indexed/fineweb_edu_text_document`。多语/中文正式模型建议改用已冻结的 Hugging Face tokenizer：

```bash
python tools/preprocess_data.py \
  --input /shared/normalized/cci3_hq.jsonl \
  --json-keys text \
  --output-prefix /shared/data/indexed/cci3_hq \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model /shared/tokenizer/340b-multilingual-tokenizer \
  --workers 64 \
  --partitions 8 \
  --append-eod
```

不要用不同 Tokenizer 生成的 `.bin` 文件放在同一个 blend 中。

## 8. 配方模拟和训练接入

```bash
# 校验权重并查看每个来源的目标 Token。
python3 examples/gpt3/simulate_340b_data_recipe.py validate
python3 examples/gpt3/simulate_340b_data_recipe.py summary \
  --profile compute_optimal_6p8t

# 生成 10,000 条“来自哪个数据源”的模拟采样计划，不读取真实文本。
python3 examples/gpt3/simulate_340b_data_recipe.py simulate \
  --profile legacy_300b \
  --records 10000 \
  --output /tmp/340b-source-schedule.jsonl

# 输出可直接传给 Megatron --data-path 的 weight/prefix token。
python3 examples/gpt3/simulate_340b_data_recipe.py megatron-blend \
  --profile legacy_300b \
  --data-root /shared/data
```

训练脚本支持 `DATA_RECIPE_FILE`、`DATA_PROFILE` 和 `DATA_ROOT`：

```bash
sbatch -A <account> -p <partition> \
  --export=ALL,DATA_RECIPE_FILE=$PWD/examples/gpt3/340b_data_recipe.json,DATA_PROFILE=legacy_300b,DATA_ROOT=/shared/data,OUTPUT_PATH=/shared/runs/gpt-340b,VOCAB_FILE=/shared/tokenizer/gpt2-vocab.json,MERGE_FILE=/shared/tokenizer/gpt2-merges.txt \
  examples/gpt3/train_gpt_340b_slurm.sh
```

切换到 `compute_optimal_6p8t` 会自动把 `TRAIN_SAMPLES` 和默认学习率衰减样本数调整到该预算，但 6.8T 作业必须重新做学习率、batch ramp-up、checkpoint 周期、数据 annealing 和总成本评审，不能只改一个环境变量就直接开跑。
