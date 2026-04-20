#!/usr/bin/env python3
"""流式解析Wikipedia XML bz2文件（性能优化版）

使用bzcat解压 + 逐行解析XML，仅做最基本清理。
复杂的Wiki标记清理留给后续分块阶段处理。
"""

import os
import sys
import json
import hashlib
import re
import time
import subprocess
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings

# 领域关键词映射（引用公共配置）
DOMAIN_KEYWORDS = settings.DOMAIN_KEYWORDS

MAIN_NS = "0"


def infer_domain(title: str, categories: list) -> str:
    """基于标题和分类推断领域"""
    text_for_match = f"{title} {' '.join(categories)}"
    domain_scores = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_for_match)
        domain_scores[domain] = score
    best_domain = max(domain_scores, key=domain_scores.get)
    return best_domain if domain_scores[best_domain] > 0 else "生活百科"


def extract_categories(text: str) -> list:
    """从Wiki文本中提取分类"""
    cats = re.findall(r'\[\[Category:([^\]]*)\]\]', text, flags=re.IGNORECASE)
    cats += re.findall(r'\[\[分类:([^\]]*)\]\]', text, flags=re.IGNORECASE)
    return list(set(cats))


def minimal_clean(text: str) -> str:
    """最小化清理 — 只移除无法阅读的标记"""
    # 移除文件/图片链接
    text = re.sub(r'\[\[(?:File|Image|文件|图像):[^\]]*\]\]', '', text, flags=re.IGNORECASE)
    # 简化内部链接 [[link|text]] → text, [[link]] → link
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)
    # 移除HTML标签
    text = re.sub(r'<[^>]+>', '', text)
    # 清理多余空行
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def parse_wiki_xml_bz2(bz2_path: str, output_dir: str, max_articles: int = 0):
    """流式解析Wikipedia bz2文件"""
    os.makedirs(output_dir, exist_ok=True)

    count = 0
    skipped_redirect = 0
    skipped_short = 0
    domain_counts = defaultdict(int)
    domain_files = {}

    for domain in list(DOMAIN_KEYWORDS.keys()) + ["生活百科"]:
        domain_dir = os.path.join(output_dir, domain)
        os.makedirs(domain_dir, exist_ok=True)
        domain_files[domain] = open(
            os.path.join(domain_dir, f"wiki_{domain}.txt"),
            'w', encoding='utf-8'
        )

    start_time = time.time()

    print(f"开始解析: {bz2_path}")
    print(f"输出目录: {output_dir}")

    proc = subprocess.Popen(
        ['bzcat', bz2_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=8 * 1024 * 1024,
    )

    in_page = False
    in_text = False
    current_title = ""
    current_text_parts = []
    current_ns = ""

    for raw_line in proc.stdout:
        line = raw_line.decode('utf-8', errors='replace').strip()

        if line == '<page>':
            in_page = True
            current_title = ""
            current_text_parts = []
            current_ns = ""
        elif line == '</page>':
            in_page = False
            in_text = False

            if current_ns != MAIN_NS:
                continue

            current_text = '\n'.join(current_text_parts)

            # 过滤重定向
            if current_text.startswith('#REDIRECT') or current_text.startswith('#重定向'):
                skipped_redirect += 1
                continue

            # 提取分类（在清理前）
            categories = extract_categories(current_text)

            # 最小化清理
            clean_text = minimal_clean(current_text)

            # 过滤过短条目
            if len(clean_text) < 100:
                skipped_short += 1
                continue

            # 推断领域
            domain = infer_domain(current_title, categories)

            # 写入
            fout = domain_files.get(domain, domain_files["生活百科"])
            fout.write(f'<doc id="{count}" title="{current_title}">\n')
            fout.write(clean_text)
            fout.write('\n</doc>\n\n')

            domain_counts[domain] += 1
            count += 1

            if count % 50000 == 0:
                elapsed = time.time() - start_time
                speed = count / elapsed
                print(f"  已解析 {count} 条 (跳转: {skipped_redirect}, 过短: {skipped_short}) "
                      f"| {speed:.0f}条/秒 | {dict(domain_counts)}")

            if max_articles > 0 and count >= max_articles:
                print(f"  达到最大条目数 {max_articles}，停止")
                proc.terminate()
                break

        elif in_page:
            if line.startswith('<title>') and line.endswith('</title>'):
                current_title = line[7:-8]
            elif line.startswith('<text'):
                if '</text>' in line:
                    # 单行 <text>...</text>
                    content = line[line.index('>') + 1:line.rindex('</text>')]
                    current_text_parts.append(content)
                else:
                    in_text = True
                    idx = line.index('>') + 1
                    if idx < len(line):
                        current_text_parts.append(line[idx:])
            elif line == '</text>':
                in_text = False
            elif in_text:
                current_text_parts.append(line)
            elif line.startswith('<ns>') and line.endswith('</ns>'):
                current_ns = line[4:-5]

    # 关闭文件
    for f in domain_files.values():
        f.close()

    elapsed = time.time() - start_time

    # 保存汇总
    summary = {
        "total_articles": count,
        "skipped_redirect": skipped_redirect,
        "skipped_short": skipped_short,
        "domain_counts": dict(domain_counts),
        "elapsed_seconds": round(elapsed, 1),
    }
    summary_path = os.path.join(output_dir, "parse_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n解析完成！")
    print(f"  总条目数: {count}")
    print(f"  跳过重定向: {skipped_redirect}")
    print(f"  跳过短条目: {skipped_short}")
    print(f"  领域分布: {dict(domain_counts)}")
    print(f"  耗时: {elapsed:.1f}秒 ({count/elapsed:.0f}条/秒)")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="流式解析Wikipedia bz2文件")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--max-articles", type=int, default=0, help="最大条目数（0=全部）")

    args = parser.parse_args()

    bz2_path = args.input or os.path.join(settings.RAW_DIR, "zhwiki-latest-pages-articles.xml.bz2")
    output_dir = args.output or os.path.join(settings.RAW_DIR, "extracted")

    if not os.path.exists(bz2_path):
        print(f"文件不存在: {bz2_path}")
        sys.exit(1)

    parse_wiki_xml_bz2(bz2_path, output_dir, args.max_articles)


if __name__ == "__main__":
    main()
