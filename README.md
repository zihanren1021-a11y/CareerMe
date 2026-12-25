# CareerMe · Multilingual AI Career Assistant

**English · 中文 · Español**  |  Zihan Ren 任子涵

把一份 PDF 简历与一个目标岗位逐项对照。先查看词汇、语义和技能覆盖三项指标，再决定是否让本机 Qwen3 给出修改建议。

![CareerMe with a synthetic resume](docs/demo.png)

## 用户需求与产品设计

项目起源于 UW INFO 200 的移民求职体验调研和 Figma 原型。17 份探索性问卷为语言障碍与求职指导需求提供了线索。个人开发的 2.0 将范围缩小到一次求职决策，优先解决如何看懂岗位、找到已有证据与调整简历。语言切换保留当前匹配结果，生成式建议需要按新语言重新生成。

## 启动

已有 CareerMe 环境可直接在仓库根目录执行下列命令。

```bash
conda activate careerme
python -m streamlit run app.py --server.address 127.0.0.1
```

若从零开始，先创建 Python 3.11 环境并安装依赖。

```bash
conda create -n careerme python=3.11 -y
conda activate careerme
python -m pip install -r requirements.txt
```

首次匹配需联网获取 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2。已下载的模型目录可以通过 CM_MODEL 指定。要生成 AI 建议，请安装并打开 Ollama，在终端运行 `ollama pull qwen3:4b`。无 Ollama 时仍可使用匹配。应用向运行 Python 的机器上的 localhost:11434 发出请求。请勿将含私人简历的应用部署在开放服务器上。调试区可能显示个人信息。

## 评分

1. pypdf 提取 PDF 文字。扫描件需先做 OCR。
2. TF-IDF 结合中文双字片段、词汇及归一化技能名。多语言 MiniLM 分块嵌入后，为每个岗位片段取最相似的简历片段，再取平均。
3. 归一化的岗位技能中，简历提及的比例即技能覆盖率。词典无法可靠判断否定语义或区分必需项与加分项。
4. 文本、语义、技能的权重分别为 20%、40%、40%。指标不可用时重新分配权重。分数不预测录取概率。
5. 用户按需调用 Qwen3。程序校验四个 JSON 栏目，拦截部分无效输出，最多重试一次。结构校验不能验证事实。

## 复现实验

```bash
python tests/check.py
python evaluation/evaluation.py
python evaluation/weights.py
```

首个脚本以模拟响应测试三语生成接口、技能匹配和异常分支。后两项在 results 下重建评分与调权 CSV。原始合成样本在 data/cases.txt。

| 排序方法 | NDCG@5 | Spearman ρ | 首位命中率 |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.8328 | 0.6100 | 78.47% |
| 多语言语义向量 | 0.8896 | 0.6045 | 93.06% |
| 技能覆盖率 | 0.8350 | 0.6525 | 90.97% |
| 混合评分 | 0.8963 | 0.6219 | 94.44% |

8 类简历和 8 类岗位组成 64 个基础组合，三语扩展后为 576 对合成输入。标签由 AI 预设。结果用于原型对比，未验证真实招聘效果。参见[评估方法与局限](docs/evaluation.md)。
