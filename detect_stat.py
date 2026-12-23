"""
detect_stat.py
不加载任何大模型，仅基于文本统计特征对 data/human/、data/ai_raw/、data/ai_rewritten/
目录下的所有 .txt 文件进行计算，并将结果保存到 results/stat_detection.csv。

计算的特征：
  - sentence_len_std  : 按句号/问号/感叹号分句后，句子长度的标准差（总体标准差）
  - punct_density     : 标点符号数量 / 总字符数
"""

import os
import csv
import re
import string
import statistics

# ======================== 路径与配置 ========================

# 项目根目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 三个待遍历的数据集目录
HUMAN_DIR = os.path.join(BASE_DIR, "data", "human")
AI_RAW_DIR = os.path.join(BASE_DIR, "data", "ai_raw")
AI_REWRITTEN_DIR = os.path.join(BASE_DIR, "data", "ai_rewritten")

# 结果输出目录与 CSV 文件
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUTPUT_CSV = os.path.join(RESULTS_DIR, "stat_detection.csv")

# 用于分句的标点：中英文句号、问号、感叹号
SENTENCE_SPLIT_RE = re.compile(r"[。？！.!?]")

# 标点符号集合：英文标点（string.punctuation）+ 常见中文标点
PUNCTUATION = set(string.punctuation) | set("，。！？、；：“”‘’（）《》【】…—·「」『』〈〉")


def collect_txt_files(directory: str, condition: str):
    """
    收集指定目录下所有 .txt 文件，返回 (文件路径, condition 标签) 的列表。

    参数:
        directory: 待扫描的目录绝对路径
        condition: 条件标签，'human' / 'ai_raw' / 'ai_rewritten'

    返回:
        list of tuples: [(file_path, condition), ...]
    """
    files = []
    if not os.path.isdir(directory):
        print(f"[警告] 目录不存在，跳过: {directory}")
        return files

    for fname in os.listdir(directory):
        if fname.lower().endswith(".txt"):
            files.append((os.path.join(directory, fname), condition))
    return files


def read_text(file_path: str) -> str:
    """读取 txt 文件内容，优先使用 UTF-8，失败则降级为 GBK（兼容 Windows 中文）。"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(file_path, "r", encoding="gbk") as f:
            return f.read()


def calc_sentence_len_std(text: str) -> float:
    """
    按句号/问号/感叹号分句，计算句子长度的标准差（总体标准差）。

    句子长度 = 该句去除首尾空白后的字符数；空句会被过滤掉。
    若有效句子数不足 1，返回 0.0。
    """
    segments = SENTENCE_SPLIT_RE.split(text)
    lengths = []
    for seg in segments:
        clean = seg.strip()
        if clean:                     # 过滤空句
            lengths.append(len(clean))

    if len(lengths) == 0:
        return 0.0
    if len(lengths) == 1:
        return 0.0

    return statistics.pstdev(lengths)


def calc_punct_density(text: str) -> float:
    """
    计算标点符号密度：标点符号数量 / 总字符数。

    若总字符数为 0，返回 0.0。
    """
    total_chars = len(text)
    if total_chars == 0:
        return 0.0
    punct_count = sum(1 for ch in text if ch in PUNCTUATION)
    return punct_count / total_chars


def main():
    # 1. 自动创建 results 目录（若不存在）
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"[信息] 结果输出目录: {RESULTS_DIR}")

    # 2. 收集所有待统计的 txt 文件
    file_list = []
    file_list.extend(collect_txt_files(HUMAN_DIR, "human"))
    file_list.extend(collect_txt_files(AI_RAW_DIR, "ai_raw"))
    file_list.extend(collect_txt_files(AI_REWRITTEN_DIR, "ai_rewritten"))
    print(f"[信息] 共发现 {len(file_list)} 个 txt 文件待统计")

    if not file_list:
        print("[错误] 没有找到任何待统计文件，请检查 data/ 目录。")
        return

    # 3. 逐个计算统计特征并收集结果
    rows = []
    for idx, (file_path, condition) in enumerate(file_list, start=1):
        file_name = os.path.basename(file_path)
        print(f"[{idx}/{len(file_list)}] 正在统计: {condition}/{file_name} ...")

        text = read_text(file_path)
        if not text.strip():
            print(f"  [跳过] 文件内容为空: {file_path}")
            sentence_len_std = 0.0
            punct_density = 0.0
        else:
            sentence_len_std = calc_sentence_len_std(text)
            punct_density = calc_punct_density(text)

        # 保留 4 位小数
        rows.append({
            "file_name": file_name,
            "condition": condition,
            "sentence_len_std": f"{round(sentence_len_std, 4):.4f}",
            "punct_density": f"{round(punct_density, 4):.4f}",
        })
        print(f"  -> 句长标准差: {sentence_len_std:.4f}, 标点密度: {punct_density:.4f}")

    # 4. 写入 CSV 文件
    fieldnames = ["file_name", "condition", "sentence_len_std", "punct_density"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[完成] 统计结束，共处理 {len(rows)} 条记录。")
    print(f"[完成] 结果已保存至: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
