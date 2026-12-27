# CareerMe｜多语言 AI 求职与简历助手

**个人产品项目 · 任子涵（Zihan Ren） · 中文 / English / Español**

CareerMe 帮助求职者理解目标岗位要求、核对简历中的能力证据并获得针对性的改进建议。项目从面向移民求职者的移动端原型出发，逐步演进为可运行的 AI 简历与岗位匹配工具。

[个人作品集](https://zihanren1021-a11y.github.io/) · [完整项目介绍](https://zihanren1021-a11y.github.io/careerme.html) · [在线体验](https://zihanren1021-a11y.github.io/careerme-demo/) · [功能演示视频](https://zihanren1021-a11y.github.io/careerme.html#video) · [Figma 原型](https://www.figma.com/design/sY5EcqD6t0jgdjT7kB7YVR/job-finder-fadli-creative?node-id=0-1)

> 在线体验与本地完整版不同：网页端支持浏览器内 PDF 解析、匹配与技能分析，可按需下载语义模型；本地 Streamlit 版本额外支持 Ollama Qwen3 生成简历修改建议。网页不调用本机 Qwen3。

![使用合成简历的 CareerMe 2.0 截图](docs/demo.png)

## 项目演进

| 阶段 | 时间 | 主要成果 |
| --- | --- | --- |
| CareerMe 1.0 | 2024.02–2024.03 | UW INFO 200 课程中的用户研究、需求定义、Figma 移动端高保真原型 |
| CareerMe 2.0 | 2026.12 | 独立开发 AI 简历与岗位匹配工具、技能差距分析、本地生成式建议、三语界面及模型评估 |

1.0 阶段通过 17 份探索性问卷与 3 次访谈了解移民求职者面临的语言障碍、信息不对称及简历指导需求；使用 Figma 设计语言选择、岗位推荐、访客模式与简历指导等功能。

2.0 阶段将问题聚焦到「如何根据一个具体岗位改进简历」，从交互原型进一步实现可操作的网页应用，并引入文本相似度、语义相似度和技能覆盖的混合评分机制。两个版本为分阶段完成，并非连续开发两年。

## 核心功能

- **简历解析：** 使用 pypdf 提取文字版 PDF 内容，也可直接粘贴简历及岗位描述。
- **综合匹配评分：** 将 TF-IDF 文本匹配、多语言语义匹配和技能覆盖结合，并展示各项评分依据。
- **技能差距分析：** 列出岗位要求中已匹配及简历里未发现的技能。未发现不等于候选人不具备该技能。
- **AI 简历建议：** 本地 Qwen3 根据输入生成优势、待补充证据、修改建议与学习计划；不凭空添加资格或经历。
- **多语言交互：** 支持中文、英文及西班牙语，切换语言时保留已计算的匹配结果。

## 技术实现

| 模块 | 技术 |
| --- | --- |
| 产品设计 | Figma |
| 本地应用 | Python、Streamlit |
| PDF 解析 | pypdf |
| 文本分析 | scikit-learn、TF-IDF |
| 语义匹配 | Sentence Transformers（paraphrase-multilingual-MiniLM-L12-v2） |
| 生成式建议 | Ollama、Qwen3 4B |
| 在线演示 | HTML、JavaScript、PDF.js、Transformers.js |

评分使用 20% 文本、40% 语义、40% 技能权重。某项指标不可用时，对其余指标重新归一化权重。评分仅为相似性参考，不代表录取概率。

本地版本针对生成式输出进行四个 JSON 栏目的结构验证，异常时最多重试一次。结构验证不能保证内容事实完全正确，建议由用户核对。

## 评估结果

基于 8 类简历与 8 类岗位构造 64 个基础组合，英、中、西三语扩展为 576 对合成输入；共形成 72 组岗位排序。

| 排序方法 | NDCG@5 ↑ | Spearman ρ ↑ | 首位命中率 ↑ |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.8328 | 0.6100 | 78.47% |
| 多语言语义向量 | 0.8896 | 0.6045 | 93.06% |
| 技能覆盖率 | 0.8350 | 0.6525 | 90.97% |
| 混合评分 | **0.8963** | 0.6219 | **94.44%** |

混合评分在该合成数据集上的 NDCG@5 高于单独语义匹配 0.0067。标签由 AI 预设，未经过独立人工标注；三语版本共享标签，因此 576 对输入不是 576 个独立样本。实验仅验证原型排序的相对表现，不代表真实招聘效果，也不评价 Qwen3 建议的质量。

详细说明见[评估方法与局限](docs/evaluation.md)，原始评分见[metrics.csv](results/metrics.csv)。

## 本地运行

首次安装（Python 3.11）：

```bash
conda create -n careerme python=3.11 -y
conda activate careerme
python -m pip install -r requirements.txt
```

如需生成 AI 修改建议，请安装并启动 Ollama，然后拉取模型：

```bash
ollama pull qwen3:4b
```

在仓库根目录运行：

```bash
conda activate careerme
python -m streamlit run app.py --server.address 127.0.0.1
```

首次进行语义匹配时需要下载多语言 MiniLM 模型；已下载的模型目录可使用环境变量 `CM_MODEL` 指定。未安装 Ollama 时仍可使用基础匹配。应用调用运行 Python 的本机 `localhost:11434`，无需购买 API 额度。

扫描版 PDF 需先做 OCR。请勿将含私人简历的本地应用部署至开放服务器；调试区可能包含个人信息。

## 复现实验

```bash
python tests/check.py
python evaluation/evaluation.py
python evaluation/weights.py
```

测试覆盖三语生成接口的模拟响应、技能匹配与异常分支。评估与调权脚本使用 `data/cases.txt` 中的合成数据，并更新 `results/` 下的 CSV。

## 仓库结构

```text
app.py               本地 Streamlit 主应用
requirements.txt     Python 依赖
docs/                产品截图与评估说明
data/                三语合成案例
evaluation/          模型评估及调权脚本
results/             评估结果
tests/               测试脚本
```

## 后续优化方向

- 增加经授权和匿名化的真实简历及岗位样本，并引入独立人工相关性标注。
- 区分岗位必需技能与加分技能，改进否定语义与同义词识别。
- 通过真实用户可用性测试，进一步评估建议的准确性、可理解性和操作效率。
