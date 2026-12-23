# AI_Detection_Lab

文本 AI 检测鲁棒性与"去 AI 味"攻防的学术研究仓库。通过在 **human / ai_raw / ai_rewritten** 三组中文文本上运行 RoBERTa 检测器与统计特征分析，评估检测器对 AI 生成文本及对抗改写文本的识别能力，并为教师端提供多信号辅助研判流程。

## 目录结构

```
AI_Detection_Lab/
├── detect.py                 # RoBERTa 检测器打分脚本（Hello-SimpleAI/chatgpt-detector-roberta，CPU 离线）
├── detect_stat.py            # 统计特征计算（句长标准差、标点密度），不加载模型
├── plot_figures.py           # 读取 CSV，用 matplotlib 生成 3 张图
├── data/
│   ├── human/                # 人类写作样本（1.txt - 10.txt，10 篇）
│   ├── ai_raw/               # AI 原始生成文本（10 篇，正式 AI 腔）
│   └── ai_rewritten/         # 去 AI 味改写版（10 篇，口语化）
├── results/
│   ├── base_detection.csv    # RoBERTa 检测结果（file_name, condition, score, label）
│   ├── stat_detection.csv    # 统计特征结果（file_name, condition, sentence_len_std, punct_density）
│   └── figures/              # 生成的 3 张 PNG 图
├── analysis/
│   ├── human_review_protocol.md   # 教师端多信号 AI 辅助研判流程
│   └── risk_ethics_analysis.md    # 风险、伦理与技术边界分析（引用实际数据）
├── references/
│   └── bibliography.md       # 参考文献 / 模型链接
├── LICENSE                   # 代码 MIT + 文档/数据 CC BY 4.0 双许可
├── .gitignore                # 已排除 .venv/ 等
└── README.md
```

## 数据说明

| 目录 | 数量 | 内容 |
|---|---|---|
| `data/human/` | 10 篇 | 人类写作样本（含正式与口语风格） |
| `data/ai_raw/` | 10 篇 | AI 生成文本，每篇 250-350 字，正式 AI 腔（"首先/其次/综上所述"） |
| `data/ai_rewritten/` | 10 篇 | 与 ai_raw 同主题的"去 AI 味"改写版，口语化、长短句交错 |

主题涵盖：职场沟通、短视频沉迷、新能源汽车、城市垃圾分类、大学生心理健康、在线医疗、远程办公等。

## 复现步骤

### 1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install transformers torch pandas matplotlib -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> 首次下载模型需联网（可设置镜像 `$env:HF_ENDPOINT="https://hf-mirror.com"`）；模型缓存后 `detect.py` 的 `local_files_only=True` 将强制离线运行。

### 2. 运行 RoBERTa 检测

```powershell
python detect.py
```

遍历 `data/human`、`data/ai_raw`、`data/ai_rewritten` 下所有 `.txt`，输出 AI 生成概率到 `results/base_detection.csv`。

### 3. 计算统计特征（无需模型）

```powershell
python detect_stat.py
```

计算每篇文本的 `sentence_len_std`（按 。？！分句后的句长标准差）与 `punct_density`（标点数 / 总字符数），输出到 `results/stat_detection.csv`。

### 4. 绘制图表

```powershell
python plot_figures.py
```

在 `results/figures/` 下生成 3 张图（dpi=150，中文字体 Microsoft YaHei / SimHei）：
- `fig1_roberta_scores.png`：三组 RoBERTa score 箱线图（叠加均值）
- `fig2_stat_features.png`：句长标准差 + 标点密度双子图箱线图
- `fig3_evasion_summary.png`：三组 score 均值与 punct_density 均值分组柱状图

## 实验结论摘要

- **漏报严重**：`ai_raw` 的 10 篇 AI 文本被 RoBERTa 全部判为 Human，**漏报率 100%**（分数 0.0155-0.2447）。
- **误报反常**：唯一被判 AI 的是 `ai_rewritten/3.txt`（0.7484）——一篇人工改写文本，说明检测器把"改写"误判为"AI"。
- **分布重叠**：human 分数 0.0009-0.4527，与 ai_raw 区间高度重叠，单一阈值无法有效分离。
- **统计特征可规避**：ai_raw 标点密度偏低（0.0588-0.0941），经口语化改写后回升至 0.106-0.137，接近人类水平。
- **口语样本致特征失效**：human 的句长标准差出现 0.0000 与 169.0 极端值（口语文本缺少标准句读标点）。

详见 [analysis/risk_ethics_analysis.md](analysis/risk_ethics_analysis.md)。

## 伦理声明

> **本仓库仅用于检测器鲁棒性与"去 AI 味"攻防的学术研究，不提供可部署的作弊规避服务。**

- ai_rewritten 文本仅用于揭示检测器脆弱性，不面向学生提供规避指南或自动化改写工具。
- 检测分数只能作为初筛线索，**教师端不能仅凭检测分数直接认定作弊**，正式结论须以过程证据与听证为核心（见 [analysis/human_review_protocol.md](analysis/human_review_protocol.md)）。

## 许可

- 代码（`*.py`）：**MIT License**
- 文档与数据：**CC BY 4.0**
- 详见 [LICENSE](LICENSE)。
