#!/usr/bin/env python3
"""基于原始维基百科文档自动生成评估测试用例

核心原则：
1. 从 data/raw/extracted/ 原文中随机采样，不依赖 Milvus 入库数据
   → 独立于检索系统，避免"用答案出题"的评估偏差
2. ground_truth 严格来自原文，禁止编造
3. 按领域分层采样，每篇文档生成3条不同角度的问题

使用方式：
    cd rag-wiki
    python scripts/generate_eval_samples.py                     # 默认每领域10篇文档
    python scripts/generate_eval_samples.py --per-domain 5      # 每领域5篇
    python scripts/generate_eval_samples.py --output my_eval.json
"""

import sys
import os
import json
import re
import argparse
import random
import logging
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from data_pipeline.chunk_processor import WikiMarkupCleaner
from llm import get_llm
from utils.normalize import trad_to_simp

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# raw 文件目录
RAW_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "raw",
    "extracted",
)

# Wiki 标记清理器
_cleaner = WikiMarkupCleaner()

# ==================== Prompt 模板 ====================

GENERATE_PROMPT = """你是一个专业的RAG评估数据生成专家。请根据以下文档内容，生成3条高质量的测试用例。

【文档标题】{title}
【文档领域】{domain}
【文档内容】
{content}

请严格按照以下规则生成：

1. 生成3条不同角度的问题，确保多样性：
   - 第1条：针对文档中某个具体事实、数据或时间的精确问题
   - 第2条：需要引用文档中具体信息来解释某个现象或原因的问题
   - 第3条：需要综合文档中多处信息进行分析或比较的问题

2. 问题的检索自洽性（最重要！）：
   - 问题必须脱离本文档后仍能被独立理解，不能依赖"当前正在阅读某篇文章"的隐含上下文
   - 问题中必须包含关键主体名称（如组织名、人物全名、地名、事件名），不能只用"第X届理事长""该公司"等省略指代
   - 错误示例：✗ "第三届理事长是谁？" → 缺少组织名，无法检索
   - 正确示例：✓ "中国动物学会第三届理事长是谁？" → 包含完整主体，可独立检索
   - 如果问题涉及某个组织/机构/学会的人物或事件，必须在问题中明确写出该组织的全名
   - 如果问题涉及比较，必须在问题中交代比较对象所属的共同上下文

3. 硬性要求（违反则无效）：
   - ground_truth（标准答案）必须直接摘取或拼接文档中的原文原句，禁止改写、摘要或用自己的话重新表述
   - ground_truth 应直接复制文档中的相关段落或句子，保持原文的用词和表述
   - 可以从文档不同位置拼接多个原文片段，但每个片段必须是文档中的原词原句
   - 问题不要太简单（如"是什么"），也不要超出文档能回答的范围

4. 返回JSON数组格式（仅返回JSON，不要其他内容）：
[
  {{
    "question": "问题文本（必须包含完整主体名称，可独立检索）",
    "ground_truth": "直接从文档中摘取的原文内容"
  }},
  {{
    "question": "问题文本（必须包含完整主体名称，可独立检索）",
    "ground_truth": "直接从文档中摘取的原文内容"
  }},
  {{
    "question": "问题文本（必须包含完整主体名称，可独立检索）",
    "ground_truth": "直接从文档中摘取的原文内容"
  }}
]"""


# ==================== 原文采样逻辑 ====================


def _parse_raw_docs(filepath: str) -> list:
    """流式解析 raw txt 文件中的 <doc> 标签，返回 (title, content) 列表

    文件格式：
    <doc id="4" title="计算机科学">
    ...文章内容（含wiki标记）...
    </doc>
    """
    docs = []
    current_title = ""
    current_lines = []
    in_doc = False

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line_strip = line.strip()

            # 检测 <doc> 开始标签
            match = re.match(r'<doc\s+id="[^"]*"\s+title="([^"]*)"', line_strip)
            if match:
                current_title = match.group(1)
                current_lines = []
                in_doc = True
                continue

            # 检测 </doc> 结束标签
            if line_strip == "</doc>":
                if in_doc and current_title:
                    raw_content = "\n".join(current_lines)
                    docs.append({"title": current_title, "raw_content": raw_content})
                in_doc = False
                continue

            if in_doc:
                current_lines.append(line.rstrip("\n"))

    return docs


def _is_person_name(title: str) -> bool:
    """粗略判断标题是否为人物传记

    常见特征：
    - 含"·"的外国人名（如"保罗·德鲁德"）
    - 2~4个汉字且不含常见非人名词（如"角蒿""故宫"）
    - 含括号的消歧义人名（如"高兴 (业余天文学家)"）
    """
    # 外国人名：含"·"或"-"连接的多段
    if "·" in title or "‧" in title:
        return True
    # 带括号消歧义的人名
    if re.search(r"[\(（].+[\)）]", title):
        core = re.sub(r"[\s（(][^）)]*[）)]", "", title).strip()
        if 2 <= len(core) <= 4 and re.fullmatch(r"[\u4e00-\u9fa5]+", core):
            return True
    # 纯中文 2~3 字（大概率是人名，但有误伤，搭配其他手段使用）
    if re.fullmatch(r"[\u4e00-\u9fa5]{2,3}", title):
        # 排除明显不是人名的（含常见非人名后缀）
        non_person_suffixes = [
            "省",
            "市",
            "县",
            "区",
            "山",
            "河",
            "湖",
            "海",
            "岛",
            "寺",
            "庙",
            "塔",
            "桥",
            "路",
            "街",
            "门",
            "宫",
        ]
        if any(title.endswith(s) for s in non_person_suffixes):
            return False
        return True
    return False


def sample_documents_from_raw(per_domain: int, target_domains: list = None) -> dict:
    """从 data/raw/extracted/ 按领域分层随机采样文档

    流程：
    1. 读取每个领域的 raw txt 文件，解析出所有 <doc> 文章
    2. 用 WikiMarkupCleaner 清洗 wiki 标记
    3. 过滤繁体文档和内容过短的文档
    4. 多样性采样：人物传记最多占 40%，其余为组织/地点/概念/事件等
    """
    domains = target_domains or settings.EVAL_DOMAINS
    domain_docs = {}

    for domain in domains:
        raw_file = os.path.join(RAW_DIR, domain, f"wiki_{domain}.txt")
        if not os.path.exists(raw_file):
            logger.warning(f"领域 '{domain}' 的原始文件不存在: {raw_file}")
            continue

        logger.info(f"解析领域 '{domain}' 的原始文件...")
        all_docs = _parse_raw_docs(raw_file)
        logger.info(f"  共解析 {len(all_docs)} 篇文章")

        # 清洗 + 过滤
        person_candidates = []  # 人物传记
        other_candidates = []  # 非人物文档
        # 先随机打乱再过滤，避免总是取文件头部的文章
        random.shuffle(all_docs)

        for doc in all_docs:
            title = doc["title"]
            raw_content = doc["raw_content"]

            # 跳过繁体文档
            if trad_to_simp(title) != title:
                continue

            # 清洗 wiki 标记
            cleaned = _cleaner.clean(raw_content)
            cleaned = trad_to_simp(cleaned)
            title = trad_to_simp(title)

            # 过滤内容过短的文档（清洗后至少300字才有足够信息生成问题）
            if len(cleaned) < 300:
                continue

            doc_item = {
                "title": title,
                "content": cleaned,
                "domain": domain,
                "doc_id": "",  # 原文无 doc_id，留空
            }

            if _is_person_name(title):
                person_candidates.append(doc_item)
            else:
                other_candidates.append(doc_item)

            # 两边各收集够就停（避免对百万级文件全量清洗）
            if (
                len(person_candidates) >= per_domain
                and len(other_candidates) >= per_domain * 2
            ):
                break

        # 多样性混合：人物最多占 40%，其余为非人物
        max_person = max(1, int(per_domain * 0.4))
        person_pick = person_candidates[:max_person]
        other_pick = other_candidates[: per_domain - len(person_pick)]
        # 如果非人物不够，用人物补
        if len(person_pick) + len(other_pick) < per_domain:
            need = per_domain - len(person_pick) - len(other_pick)
            person_pick.extend(person_candidates[max_person : max_person + need])

        selected = other_pick + person_pick
        random.shuffle(selected)  # 混洗避免固定顺序
        domain_docs[domain] = selected
        logger.info(
            f"  领域 '{domain}': 人物 {len(person_candidates)} 篇(选{len(person_pick)}) + "
            f"其他 {len(other_candidates)} 篇(选{len(other_pick)}) = {len(selected)} 篇"
        )

    return domain_docs


# ==================== 生成与验证 ====================


def generate_samples_for_doc(llm, doc: dict) -> list:
    """使用LLM为单篇文档生成3条测试用例"""
    title = doc["title"]
    domain = doc["domain"]
    # 截取内容（避免过长），保留前4000字
    content = doc["content"][:4000]

    prompt = GENERATE_PROMPT.format(title=title, domain=domain, content=content)

    try:
        response = llm.generate(
            prompt=prompt,
            system_prompt="你是一个专业的RAG评估数据生成专家。仅返回JSON数组，不要包含任何其他文字。",
            temperature=0.3,
            max_tokens=2000,
        )

        samples = _parse_json_array(response)
        if not samples:
            logger.warning(f"  文档 '{title}' LLM返回解析失败")
            return []

        # 补充元数据
        valid_samples = []
        for s in samples:
            if not s.get("question") or not s.get("ground_truth"):
                continue

            valid_samples.append(
                {
                    "question": trad_to_simp(s["question"].strip()),
                    "ground_truth": trad_to_simp(s["ground_truth"].strip()),
                    "expected_titles": [trad_to_simp(title)],
                    "domain": domain,
                    "source_doc_id": doc.get("doc_id", ""),
                }
            )

        return valid_samples

    except Exception as e:
        logger.error(f"  文档 '{title}' 生成失败: {e}")
        return []


def _parse_json_array(response: str) -> list:
    """解析LLM返回的JSON数组"""
    # 清理思考链和markdown格式
    response = re.sub(r"<[^>]+>.*?</[^>]+>", "", response, flags=re.DOTALL)
    response = re.sub(r"```json\s*", "", response)
    response = re.sub(r"```", "", response)
    response = response.strip()

    # 尝试直接解析
    try:
        result = json.loads(response)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # 尝试提取JSON数组
    match = re.search(r"\[.*\]", response, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    return []


def verify_ground_truth(samples: list, doc: dict) -> list:
    """验证ground_truth中的关键信息是否在原文中存在

    检查策略：提取ground_truth中的中文2-gram，
    至少50%应在原文中出现。由于prompt要求直接摘取原文，
    合法答案的覆盖率通常在80%+，50%阈值已经很宽松。
    """
    content = doc["content"]
    content_clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", content)
    verified = []

    for s in samples:
        gt = s["ground_truth"]
        gt_clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", gt)

        if len(gt_clean) < 2:
            verified.append(s)
            continue

        # bigram 覆盖率
        gt_bigrams = set(gt_clean[i : i + 2] for i in range(len(gt_clean) - 1))
        hit = sum(1 for bg in gt_bigrams if bg in content_clean)
        coverage = hit / len(gt_bigrams)

        if coverage >= 0.5:
            verified.append(s)
        else:
            logger.warning(f"  疑似幻觉(覆盖率{coverage:.0%}): {s['question'][:40]}...")
    return verified


def verify_question_self_sufficiency(samples: list, doc: dict) -> list:
    """验证问题的检索自洽性：问题中是否包含源文档标题的关键信息

    核心逻辑：如果问题是从标题为"中国动物学会"的文档生成的，
    那么问题中应该包含"中国动物学会"（或其核心部分），
    否则检索系统根本无法找到对应的 chunk。

    例外：如果文档标题就是人名（如"贝时璋"），问题中包含该人名即可。

    特别处理：含"·"的外国人名（如"艾蒂安·弗朗索瓦·杰弗里"）歧义度高，
    单独的姓或名（如"杰弗里"）容易匹配到不相关人物，
    要求问题中至少包含全名中相邻两段（如"弗朗索瓦·杰弗里"）。
    """
    title = doc["title"]
    verified = []

    # 提取标题中的核心关键词（去除常见后缀）
    title_clean = re.sub(r"[（(][^）)]*[）)]", "", title).strip()

    # 对于太短的标题（<=2字，如人名），跳过此检查
    if len(title_clean) <= 2:
        return samples

    # 判断是否为外国人名（含"·"分隔符）
    is_foreign_name = "·" in title_clean or "‧" in title_clean

    for s in samples:
        question = s["question"]

        # 标题的核心部分是否出现在问题中
        # 先检查完整标题
        if title_clean in question:
            verified.append(s)
            continue

        if is_foreign_name:
            # 外国人名：要求至少包含相邻两段（如"弗朗索瓦·杰弗里"），
            # 单独的"杰弗里"歧义太大不足以定位
            name_parts = re.split(r"[·‧]", title_clean)
            name_parts = [p.strip() for p in name_parts if p.strip()]

            found = False
            if len(name_parts) >= 2:
                # 检查任意相邻两段组合是否出现在问题中
                for j in range(len(name_parts) - 1):
                    bigram = f"{name_parts[j]}·{name_parts[j + 1]}"
                    if bigram in question:
                        found = True
                        break
                    # 也检查无分隔符的拼接（LLM有时省略·）
                    bigram_no_dot = f"{name_parts[j]}{name_parts[j + 1]}"
                    if bigram_no_dot in question:
                        found = True
                        break
            elif len(name_parts) == 1 and name_parts[0] in question:
                found = True

            if found:
                verified.append(s)
                continue
        else:
            # 非外国人名：检查标题的主要中文片段
            cn_segments = re.findall(r"[\u4e00-\u9fa5]{3,}", title_clean)
            if cn_segments and any(seg in question for seg in cn_segments):
                verified.append(s)
                continue

        # 未命中：尝试修复（在问题开头补充标题上下文）
        fixed_question = f"关于{title_clean}，{question}"
        s["question"] = fixed_question
        verified.append(s)
        logger.info(f"  [自洽修复] 补充主体 '{title_clean}' → {fixed_question[:50]}...")

    return verified


# ==================== 主流程 ====================


def main():
    parser = argparse.ArgumentParser(
        description="基于原始维基百科文档自动生成评估测试用例"
    )
    parser.add_argument(
        "--per-domain",
        type=int,
        default=10,
        help="每个领域采样的文档数（默认10，每篇生成3条用例）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出文件路径（默认 evaluation/data/eval_samples.json）",
    )
    parser.add_argument(
        "--domains",
        type=str,
        default=None,
        help="指定领域（逗号分隔），如 '自然科学,技术工程'。默认全部5个领域",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="追加到现有文件而非覆盖",
    )
    args = parser.parse_args()

    output_path = args.output or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "evaluation",
        "data",
        "eval_samples.json",
    )

    # 1. 从原文采样
    logger.info("=" * 60)
    logger.info("Step 1: 从 data/raw/extracted/ 原文按领域分层采样")
    logger.info("=" * 60)

    # 解析领域筛选
    target_domains = None
    if args.domains:
        target_domains = [d.strip() for d in args.domains.split(",")]
        logger.info(f"指定领域: {target_domains}")

    domain_docs = sample_documents_from_raw(args.per_domain, target_domains)

    total_docs = sum(len(docs) for docs in domain_docs.values())
    logger.info(f"共采样 {total_docs} 篇文档")

    if total_docs == 0:
        logger.error("未采样到任何文档，请检查 data/raw/extracted/ 目录")
        return

    # 2. 使用LLM逐篇生成测试用例
    logger.info("=" * 60)
    logger.info("Step 2: 使用远程LLM生成测试用例")
    logger.info("=" * 60)
    llm = get_llm()
    all_samples = []

    for domain, docs in domain_docs.items():
        logger.info(f"\n--- 领域: {domain} ({len(docs)} 篇) ---")
        for i, doc in enumerate(docs):
            logger.info(f"  [{i + 1}/{len(docs)}] 生成: {doc['title'][:30]}...")

            # LLM生成
            samples = generate_samples_for_doc(llm, doc)
            if not samples:
                continue

            # 验证ground_truth来源
            verified = verify_ground_truth(samples, doc)
            # 验证问题检索自洽性（补全缺失主体）
            verified = verify_question_self_sufficiency(verified, doc)
            all_samples.extend(verified)

            logger.info(f"    生成{len(samples)}条 → 验证通过{len(verified)}条")

            # 每篇文档处理完后自动保存进度，防止中途中断丢失
            if len(all_samples) > 0:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(all_samples, f, ensure_ascii=False, indent=2)

    logger.info(f"\n共生成 {len(all_samples)} 条有效测试用例")

    # 3. 保存结果
    logger.info("=" * 60)
    logger.info("Step 3: 保存结果")
    logger.info("=" * 60)

    if args.append and os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        logger.info(f"追加模式：已有 {len(existing)} 条，新增 {len(all_samples)} 条")
        all_samples = existing + all_samples

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)

    logger.info(f"已保存至: {output_path}")

    # 4. 打印统计
    logger.info("=" * 60)
    logger.info("统计汇总")
    logger.info("=" * 60)
    domain_count = defaultdict(int)
    for s in all_samples:
        domain_count[s["domain"]] += 1

    logger.info("按领域:")
    for d, c in sorted(domain_count.items()):
        logger.info(f"  {d}: {c} 条")
    logger.info(f"总计: {len(all_samples)} 条")


if __name__ == "__main__":
    main()
