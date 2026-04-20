#!/usr/bin/env python3
"""阶段1：加载原始数据 → 清洗 → 分块 → 写入JSONL

流式处理：逐文档加载、逐块写入，内存占用恒定。
输出：data/processed/wiki_chunks_{domain}.jsonl

用法：
    python scripts/process_chunks.py                    # 全量处理
    python scripts/process_chunks.py --domain 自然科学   # 只处理某个领域
    python scripts/process_chunks.py --max-docs 1000     # 限制文档数（调试用）
"""

import os
import sys
import json
import time
import argparse
import logging

logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from data_pipeline.wiki_loader import WikiLoader
from data_pipeline.chunk_processor import ChunkProcessor
from utils.normalize import trad_to_simp


def chunk_to_dict(chunk) -> dict:
    """将WikiChunk转为可序列化的字典（繁体→简体）"""
    return {
        "doc_id": chunk.doc_id,
        "content": trad_to_simp(chunk.content),
        "title": trad_to_simp(chunk.title),
        "doc_type": chunk.doc_type,
        "source_path": chunk.source_path,
        "category": chunk.category,
        "domain": chunk.domain,
        "source_file": chunk.source_file,
        "doc_timestamp": chunk.doc_timestamp,
        "chunk_index": chunk.chunk_index,
        "parent_doc_id": chunk.parent_doc_id,
        "metadata": chunk.metadata,
    }


def repair_jsonl(filepath: str) -> int:
    """修复JSONL文件中的坏行（通常是崩溃导致的尾部截断行）

    扫描整个文件，移除所有无法解析的行，将坏行写入 .repaired 日志。
    返回修复的行数。
    """
    if not os.path.exists(filepath):
        return 0

    good_lines = []
    bad_lines = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
                good_lines.append(line)
            except json.JSONDecodeError:
                bad_lines.append((line_no, stripped))

    if not bad_lines:
        return 0

    # 记录坏行到 .repaired 文件，方便排查
    repaired_path = filepath + ".repaired"
    with open(repaired_path, "a", encoding="utf-8") as rf:
        for line_no, content in bad_lines:
            rf.write(f"[行{line_no}] {content}\n")

    # 用好行覆盖原文件
    with open(filepath, "w", encoding="utf-8") as f:
        f.writelines(good_lines)

    logger.warning(
        f"JSONL修复: {filepath} 移除了 {len(bad_lines)} 行坏数据，"
        f"坏行已记录到 {repaired_path}"
    )
    return len(bad_lines)


def count_existing_lines(filepath: str) -> int:
    """快速统计JSONL文件已有行数（用于断点续处理）"""
    if not os.path.exists(filepath):
        return 0
    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def get_existing_doc_ids(filepath: str) -> set:
    """从JSONL文件读取已有的parent_doc_id集合（用于断点续处理）

    注意：调用前应先调用 repair_jsonl() 修复坏行，
    此处仍保留容错以防万一。
    """
    doc_ids = set()
    if not os.path.exists(filepath):
        return doc_ids
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                doc_ids.add(obj.get("parent_doc_id", ""))
            except json.JSONDecodeError as e:
                logger.warning(f"JSONL解析失败，跳过坏行: {e} | 文件: {filepath}")
                continue
    return doc_ids


def process_domain(
    loader: WikiLoader,
    processor: ChunkProcessor,
    domain_dir: str,
    output_path: str,
    max_docs: int = 0,
):
    """处理单个领域的目录"""
    domain_name = os.path.basename(domain_dir)

    # 先修复可能的坏行（上次崩溃留下的截断行）
    repaired = repair_jsonl(output_path)
    if repaired > 0:
        print(f"  [{domain_name}] 已修复 {repaired} 行坏数据")

    # 断点续处理：跳过已处理的文档
    existing_parent_ids = get_existing_doc_ids(output_path)
    existing_chunks = count_existing_lines(output_path)
    skip_mode = len(existing_parent_ids) > 0
    if skip_mode:
        print(
            f"  已有 {existing_chunks} 个分块（{len(existing_parent_ids)} 篇文档），跳过已处理文档"
        )

    doc_count = 0
    chunk_count = 0
    new_chunk_count = 0
    skipped = 0
    start_time = time.time()

    # 遍历领域目录下的文件
    for fname in sorted(os.listdir(domain_dir)):
        if not fname.endswith((".txt", ".json", ".xml")):
            continue
        fpath = os.path.join(domain_dir, fname)

        # 逐文档流式解析
        with open(output_path, "a", encoding="utf-8") as fout:
            for doc in loader.stream_file(fpath):
                doc_count += 1

                # 断点续处理：跳过已有文档
                if skip_mode and doc.doc_id in existing_parent_ids:
                    skipped += 1
                    continue

                # 分块
                chunks = processor.process_document(doc)
                if not chunks:
                    continue

                # 逐块写入JSONL
                for chunk in chunks:
                    fout.write(
                        json.dumps(chunk_to_dict(chunk), ensure_ascii=False) + "\n"
                    )
                    new_chunk_count += 1

                chunk_count += len(chunks)

                # 进度日志（每1万篇）
                if doc_count % 10000 == 0:
                    elapsed = time.time() - start_time
                    speed = doc_count / elapsed if elapsed > 0 else 0
                    print(
                        f"  [{domain_name}] {doc_count}篇 → {chunk_count}块(新{new_chunk_count}) "
                        f"| {speed:.0f}篇/秒 | 跳过{skipped}"
                    )

                if max_docs > 0 and doc_count >= max_docs:
                    break

        if max_docs > 0 and doc_count >= max_docs:
            break

    elapsed = time.time() - start_time
    total_chunks = existing_chunks + new_chunk_count
    print(
        f"  [{domain_name}] 完成: {doc_count}篇 → {total_chunks}块(新{new_chunk_count}) "
        f"| 耗时{elapsed:.1f}s | 跳过{skipped}"
    )
    return doc_count, total_chunks, new_chunk_count


def main():
    parser = argparse.ArgumentParser(description="阶段1：加载→清洗→分块→写JSONL")
    parser.add_argument("--data-dir", type=str, default=None, help="原始数据目录")
    parser.add_argument(
        "--output-dir", type=str, default=None, help="输出目录（默认data/processed）"
    )
    parser.add_argument("--domain", type=str, default=None, help="只处理指定领域")
    parser.add_argument(
        "--max-docs", type=int, default=0, help="每个领域最大文档数（0=全部）"
    )
    args = parser.parse_args()

    data_dir = args.data_dir or os.path.join(settings.RAW_DIR, "extracted")
    output_dir = args.output_dir or settings.PROCESSED_DIR
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(data_dir):
        print(f"数据目录不存在: {data_dir}")
        print("请先运行: python scripts/parse_wiki_xml.py")
        sys.exit(1)

    print("=" * 60)
    print("阶段1：加载 → 清洗 → 分块 → 写JSONL")
    print("=" * 60)
    print(f"  输入: {data_dir}")
    print(f"  输出: {output_dir}")

    loader = WikiLoader(raw_dir=data_dir)
    processor = ChunkProcessor(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )

    # 收集要处理的领域目录
    domain_dirs = []
    for entry in sorted(os.listdir(data_dir)):
        full_path = os.path.join(data_dir, entry)
        if not os.path.isdir(full_path) or entry.startswith("."):
            continue
        if args.domain and entry != args.domain:
            continue
        domain_dirs.append((entry, full_path))

    if not domain_dirs:
        print("未找到可处理的领域目录")
        sys.exit(1)

    print(f"  待处理领域: {', '.join(d[0] for d in domain_dirs)}")

    total_start = time.time()
    grand_docs = 0
    grand_chunks = 0
    grand_new = 0

    for domain_name, domain_path in domain_dirs:
        output_path = os.path.join(output_dir, f"wiki_chunks_{domain_name}.jsonl")
        print(f"\n处理领域: {domain_name}")
        print(f"  输出: {output_path}")

        docs, chunks, new = process_domain(
            loader=loader,
            processor=processor,
            domain_dir=domain_path,
            output_path=output_path,
            max_docs=args.max_docs,
        )
        grand_docs += docs
        grand_chunks += chunks
        grand_new += new

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 60}")
    print("全部完成！")
    print(f"  处理文档: {grand_docs}")
    print(f"  总分块: {grand_chunks}（新写入: {grand_new}）")
    print(f"  总耗时: {total_elapsed:.1f}秒")

    # 列出输出文件
    print("\n输出文件:")
    for domain_name, _ in domain_dirs:
        fpath = os.path.join(output_dir, f"wiki_chunks_{domain_name}.jsonl")
        if os.path.exists(fpath):
            size_mb = os.path.getsize(fpath) / 1024 / 1024
            lines = count_existing_lines(fpath)
            print(f"  {domain_name}: {lines} 块, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
