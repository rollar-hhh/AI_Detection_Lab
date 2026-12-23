"""
plot_figures.py
读取 results/base_detection.csv 与 results/stat_detection.csv，
用 pandas + matplotlib 绘制 3 张图，保存到 results/figures/。

图：
  fig1_roberta_scores.png  : 三组 RoBERTa score 箱线图（叠加均值）
  fig2_stat_features.png   : 左右子图：sentence_len_std / punct_density 箱线图
  fig3_evasion_summary.png : 分组柱状图，对比三组 score 均值与 punct_density 均值
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 非交互后端，避免无显示环境报错
import matplotlib.pyplot as plt

# ======================== 全局字体与显示设置 ========================
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号
DPI = 150

# ======================== 路径配置 ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
BASE_CSV = os.path.join(RESULTS_DIR, "base_detection.csv")
STAT_CSV = os.path.join(RESULTS_DIR, "stat_detection.csv")

# 统一的组别顺序与配色
CONDITIONS = ["human", "ai_raw", "ai_rewritten"]
COND_LABELS = ["human", "ai_raw", "ai_rewritten"]
COLORS = ["#4C72B0", "#DD8452", "#55A868"]  # 蓝 / 橙 / 绿


def load_data():
    """读取两份 CSV，并按指定组别顺序排序。"""
    base = pd.read_csv(BASE_CSV)
    stat = pd.read_csv(STAT_CSV)
    # 将 condition 转为有序分类，保证绘图顺序一致
    for df in (base, stat):
        df["condition"] = pd.Categorical(df["condition"], categories=CONDITIONS, ordered=True)
    base = base.sort_values("condition").reset_index(drop=True)
    stat = stat.sort_values("condition").reset_index(drop=True)
    return base, stat


def add_boxplot_with_mean(ax, data, column, title, ylabel, note=None):
    """
    在指定 ax 上绘制分组箱线图，并叠加均值点 + 均值文字。

    参数:
        data   : DataFrame，含 condition 列与数值列
        column : 要绘制的数值列名
        note   : 可选，图底部额外说明文字（如极端值图注）
    """
    groups = [data.loc[data["condition"] == c, column].values for c in CONDITIONS]
    bp = ax.boxplot(
        groups,
        tick_labels=COND_LABELS,  # matplotlib 3.9+ 用 tick_labels 替代 labels
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "red", "markeredgecolor": "red", "markersize": 7},
        medianprops={"color": "black", "linewidth": 1.5},
        flierprops={"marker": "o", "markerfacecolor": "gray", "markersize": 5, "alpha": 0.6},
    )
    # 给每个箱子上色
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # 在均值点旁标注均值数值
    for i, c in enumerate(CONDITIONS):
        vals = data.loc[data["condition"] == c, column].values
        mean_val = float(np.mean(vals))
        ax.text(i + 1, mean_val, f"  均值={mean_val:.4f}", va="center", ha="left",
                fontsize=9, color="darkred")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    if note:
        ax.text(0.5, -0.18, note, transform=ax.transAxes, ha="center",
                fontsize=9, color="#555555", style="italic")


def main():
    # 1. 创建 figures 目录
    os.makedirs(FIG_DIR, exist_ok=True)

    base, stat = load_data()
    print("[信息] base_detection.csv 行数:", len(base))
    print("[信息] stat_detection.csv 行数:", len(stat))

    # ============== 图 1：RoBERTa score 箱线图 ==============
    fig1, ax1 = plt.subplots(figsize=(8, 5.5))
    add_boxplot_with_mean(
        ax1, base, "score",
        title="RoBERTa 检测器分数分布",
        ylabel="AI 生成概率 (score)",
        note="红色菱形为均值；score>0.5 判定为 AI，三组样本均各 10 篇",
    )
    ax1.axhline(0.5, color="red", linestyle=":", linewidth=1, alpha=0.7)
    ax1.text(0.02, 0.52, "判定阈值 0.5", transform=ax1.get_yaxis_transform(),
             fontsize=9, color="red")
    fig1.tight_layout()
    fig1_path = os.path.join(FIG_DIR, "fig1_roberta_scores.png")
    fig1.savefig(fig1_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig1)
    print(f"[完成] {fig1_path}")

    # ============== 图 2：统计特征双箱线图 ==============
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(13, 5.5))

    # 左：句长标准差（保留 human 的 169 极端值，并加图注）
    add_boxplot_with_mean(
        ax2a, stat, "sentence_len_std",
        title="句长标准差分布 (sentence_len_std)",
        ylabel="句长标准差",
        note="human 组出现 0 与 169 极端值：口语样本缺少标准句读标点，导致按。？！分句失效",
    )

    # 右：标点密度
    add_boxplot_with_mean(
        ax2b, stat, "punct_density",
        title="标点密度分布 (punct_density)",
        ylabel="标点密度 (标点数/总字符数)",
        note="ai_raw 标点密度偏低；ai_rewritten 经口语改写后回升，接近 human 水平",
    )
    fig2.suptitle("文本统计特征对比", fontsize=14, fontweight="bold", y=1.02)
    fig2.tight_layout()
    fig2_path = os.path.join(FIG_DIR, "fig2_stat_features.png")
    fig2.savefig(fig2_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig2)
    print(f"[完成] {fig2_path}")

    # ============== 图 3：分组柱状图（score 均值 vs punct_density 均值）==============
    score_means = [base.loc[base["condition"] == c, "score"].mean() for c in CONDITIONS]
    punct_means = [stat.loc[stat["condition"] == c, "punct_density"].mean() for c in CONDITIONS]

    x = np.arange(len(CONDITIONS))
    width = 0.35

    fig3, ax3 = plt.subplots(figsize=(9, 5.5))
    # score 使用左轴
    bars_score = ax3.bar(x - width / 2, score_means, width, label="score 均值",
                         color=COLORS[0], alpha=0.85)
    ax3.set_ylabel("score 均值 (左轴)", color=COLORS[0], fontsize=11)
    ax3.tick_params(axis="y", labelcolor=COLORS[0])
    ax3.set_ylim(0, max(score_means) * 1.35 if max(score_means) > 0 else 1)

    # punct_density 使用右轴（数量级不同，避免被压成一条线）
    ax3b = ax3.twinx()
    bars_punct = ax3b.bar(x + width / 2, punct_means, width, label="punct_density 均值",
                          color=COLORS[2], alpha=0.85)
    ax3b.set_ylabel("punct_density 均值 (右轴)", color=COLORS[2], fontsize=11)
    ax3b.tick_params(axis="y", labelcolor=COLORS[2])
    ax3b.set_ylim(0, max(punct_means) * 1.35 if max(punct_means) > 0 else 1)

    # 柱顶标数值
    for bar, val in zip(bars_score, score_means):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, val in zip(bars_punct, punct_means):
        ax3b.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                  f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                  color=COLORS[2])

    ax3.set_xticks(x)
    ax3.set_xticklabels(COND_LABELS)
    ax3.set_title("三组 score 均值与 punct_density 均值对比", fontsize=13, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.3)

    # 合并图例
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)

    fig3.tight_layout()
    fig3_path = os.path.join(FIG_DIR, "fig3_evasion_summary.png")
    fig3.savefig(fig3_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig3)
    print(f"[完成] {fig3_path}")

    print("\n[全部完成] 3 张图已保存至:", FIG_DIR)


if __name__ == "__main__":
    main()
