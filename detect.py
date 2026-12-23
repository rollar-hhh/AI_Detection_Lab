"""
detect.py
使用 Hello-SimpleAI/chatgpt-detector-roberta 模型对 data/human/、data/ai_raw/、
data/ai_rewritten/ 目录下的所有 .txt 文件进行 AI 生成概率检测，
并将结果保存到 results/base_detection.csv。
"""

import os
import csv
from transformers import pipeline

# ======================== 路径与配置 ========================

# 项目根目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 三个待遍历的数据集目录
HUMAN_DIR = os.path.join(BASE_DIR, "data", "human")
AI_RAW_DIR = os.path.join(BASE_DIR, "data", "ai_raw")
AI_REWRITTEN_DIR = os.path.join(BASE_DIR, "data", "ai_rewritten")

# 结果输出目录与 CSV 文件
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUTPUT_CSV = os.path.join(RESULTS_DIR, "base_detection.csv")

# HuggingFace 模型名称
MODEL_NAME = "Hello-SimpleAI/chatgpt-detector-roberta"


def collect_txt_files(directory: str, condition: str):
    """
    收集指定目录下所有 .txt 文件，返回 (文件路径, condition 标签) 的列表。

    参数:
        directory: 待扫描的目录绝对路径
        condition: 条件标签，'human' 或 'ai_raw'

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


def extract_score(result) -> float:
    """
    从 pipeline 的返回结果中提取 AI 生成概率（0~1 的浮点数，保留 4 位小数）。

    Hello-SimpleAI/chatgpt-detector-roberta 的 label 通常是 'Human' / 'ChatGPT'（或 'AI'），
    按不区分大小写的规则匹配：
      - label 包含 'human'      -> AI 概率 = 1 - score
      - label 包含 'ai' 或 'chatgpt' -> AI 概率 = score
    若都匹配不到，则回退到原来的 LABEL_1 / 最高分逻辑。
    """
    # 将返回结构归一化为 list[dict]
    items = result
    if isinstance(result, dict):
        items = [result]
    elif isinstance(result, list):
        # 单条输入且 return_all_scores=True 时，pipeline 可能返回 [[{...}, {...}]]
        if len(result) == 1 and isinstance(result[0], list):
            items = result[0]

    if not isinstance(items, list):
        return 0.0

    # 1) 优先按语义 label 匹配：label 包含 'human' -> AI 概率 = 1 - score
    for item in items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).lower()
        if "human" in label:
            return round(1.0 - float(item.get("score", 0.0)), 4)

    # 2) 其次匹配：label 包含 'ai' 或 'chatgpt' -> AI 概率 = score
    for item in items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).lower()
        if "ai" in label or "chatgpt" in label:
            return round(float(item.get("score", 0.0)), 4)

    # 3) 找不到匹配时，回退到原来的 LABEL_1 / 最高分逻辑
    for item in items:
        if isinstance(item, dict) and item.get("label") == "LABEL_1":
            return round(float(item.get("score", 0.0)), 4)
    best = max(items, key=lambda x: x.get("score", 0.0) if isinstance(x, dict) else 0.0)
    return round(float(best.get("score", 0.0)), 4) if isinstance(best, dict) else 0.0


def main():
    # 1. 自动创建 results 目录（若不存在）
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"[信息] 结果输出目录: {RESULTS_DIR}")

    # 2. 收集所有待检测的 txt 文件
    file_list = []
    file_list.extend(collect_txt_files(HUMAN_DIR, "human"))
    file_list.extend(collect_txt_files(AI_RAW_DIR, "ai_raw"))
    file_list.extend(collect_txt_files(AI_REWRITTEN_DIR, "ai_rewritten"))
    print(f"[信息] 共发现 {len(file_list)} 个 txt 文件待检测")

    if not file_list:
        print("[错误] 没有找到任何待检测文件，请检查 data/human/、data/ai_raw/、data/ai_rewritten/ 目录。")
        return

    # 3. 加载模型（强制使用 CPU，device=-1；local_files_only=True 强制离线，避免联网卡住）
    print(f"[信息] 正在加载模型: {MODEL_NAME} ...")
    detector = pipeline(
        task="text-classification",
        model=MODEL_NAME,
        device=-1,                # -1 表示使用 CPU
        local_files_only=True,    # 强制只从本地缓存加载，不联网
        return_all_scores=True,
        truncation=True,          # 避免超长文本报错
        max_length=512,           # RoBERTa 的最大输入长度
    )
    print("[信息] 模型加载完成。")

    # 4. 逐个检测并收集结果
    rows = []
    for idx, (file_path, condition) in enumerate(file_list, start=1):
        file_name = os.path.basename(file_path)
        print(f"[{idx}/{len(file_list)}] 正在检测: {condition}/{file_name} ...")

        # 读取文本内容
        text = read_text(file_path)
        if not text.strip():
            print(f"  [跳过] 文件内容为空: {file_path}")
            continue

        # 调用 pipeline 进行分类
        try:
            result = detector(text)
            score = extract_score(result)
        except Exception as e:
            print(f"  [错误] 检测失败: {e}")
            score = 0.0

        # 根据 score 判定标签
        label = "AI" if score > 0.5 else "Human"

        # 保留四位小数
        score_rounded = round(score, 4)

        rows.append({
            "file_name": file_name,
            "condition": condition,
            "score": f"{score_rounded:.4f}",
            "label": label,
        })
        print(f"  -> AI 概率: {score_rounded:.4f}, 判定: {label}")

    # 5. 写入 CSV 文件
    fieldnames = ["file_name", "condition", "score", "label"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[完成] 检测结束，共处理 {len(rows)} 条记录。")
    print(f"[完成] 结果已保存至: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
