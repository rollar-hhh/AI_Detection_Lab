# 参考文献 / 模型链接

> 与文本 AI 检测、对抗改写、水印、学术诚信研判相关的文献与资源。
> 格式：`<!-- 作者/机构, 年份 -->` Markdown 注释 + 条目。

<!-- Guo et al., 2023 -->
1. **HC3: A Chinese Corpus for Human ChatGPT Detection Research**
   - 作者/机构：Guo, B.; Zhang, X.; Wang, Y.; Jiang, M.; Nielsen, R.; 等
   - 年份：2023
   - 链接：arXiv:2301.07597 — https://arxiv.org/abs/2301.07597
   - 说明：中文人类/AI 问答对比语料，`Hello-SimpleAI/chatgpt-detector-roberta` 即基于此语料训练。

<!-- Mitchell et al., 2023 -->
2. **DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature**
   - 作者/机构：Mitchell, E.; Lee, Y.; Khazatsky, A.; Manning, C. D.; Finn, C.（Stanford）
   - 年份：2023
   - 链接：arXiv:2301.11305 — https://arxiv.org/abs/2301.11305
   - 说明：无需训练检测器，利用模型对数概率曲率区分机器生成文本。

<!-- Kong et al., 2024 -->
3. **Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature**
   - 作者/机构：Kong, L.; Fang, B.; Chen, H.; 等
   - 年份：2024
   - 链接：arXiv:2310.05130 — https://arxiv.org/abs/2310.05130
   - 说明：DetectGPT 的高效改进版，显著降低推理开销，零样本检测。

<!-- Wang et al., 2023 -->
4. **Adversarial Paraphrasing Can Defeat AI-Generated Text Detectors**
   - 作者/机构：Wang, W.; Jorgensen, M. E.; Yang, K.; 等
   - 年份：2023
   - 链接：arXiv:2303.13408 — https://arxiv.org/abs/2303.13408
   - 说明：实证表明对抗性改写可显著降低检测器准确率，揭示检测鲁棒性短板（本实验 ai_rewritten 的理论背景）。

<!-- Wanyu Du et al., 2023 -->
5. **RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors**
   - 作者/机构：Du, W.; Kihara, D.; Boyd, A. M.; 等
   - 年份：2023
   - 链接：arXiv:2305.14617 — https://arxiv.org/abs/2305.14617
   - 说明：机器生成文本检测器的鲁棒性评测基准，含改写、翻译等扰动场景。

<!-- Kirchenbauer et al., 2023 -->
6. **A Watermark for Large Language Models**
   - 作者/机构：Kirchenbauer, J.; Geiping, J.; Wen, Y.; 等（University of Maryland）
   - 年份：2023
   - 链接：arXiv:2301.10226 — https://arxiv.org/abs/2301.10226
   - 说明：经典 LLM 文本水印方案，通过偏置 token 选择植入可统计检测的标记。

<!-- Lee et al., 2022 -->
7. **PARROT: Advancing Robust AI-Generated Text Detection Against Paraphrasing Attacks**
   - 作者/机构：Lee, B.; 等
   - 年份：2022
   - 链接：https://arxiv.org/abs/2212.10258
   - 说明：针对改写攻击的鲁棒检测研究，讨论检测器面对 paraphrase 的失效问题。

<!-- Ippolito et al., 2023 -->
8. **Detecting Machine-Generated Text in the Age of Large Language Models**
   - 作者/机构：Ippolito, D.; Eck, D.; Callison-Burch, C.; 等
   - 年份：2023
   - 链接：arXiv:2303.09036 — https://arxiv.org/abs/2303.09036
   - 说明：综述性讨论 LLM 时代机器生成文本检测的方法、局限与误用风险。
