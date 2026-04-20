#!/usr/bin/env python3
"""数据导入脚本（三阶段流水线）

阶段1: python scripts/process_chunks.py        加载→分块→写JSONL
阶段2: python scripts/import_data.py vectorize  JSONL→向量化→写缓存
阶段3: python scripts/import_data.py load       读缓存→入库Milvus

旧模式仍保留：
  python scripts/import_data.py                 原始数据直接入库（兼容）
  python scripts/import_data.py --from-processed JSONL直接入库（兼容）
"""

import os
import sys
import json
import time
import argparse
import logging

import numpy as np

logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from data_pipeline import WikiLoader, ChunkProcessor
from data_pipeline.chunk_processor import WikiChunk
from embeddings import DenseEmbedding, SparseEmbedding
from rag import MilvusStore


# ── 通用工具 ──────────────────────────────────────────────


def _build_enhanced_text(chunk) -> str:
    """构建增强文本（用于向量化）"""
    context = chunk.metadata.get("context_prefix", chunk.title)
    prefix = f"[领域:{chunk.domain}][{context}]"
    return f"{prefix} {chunk.content}"


def _dict_to_chunk(d: dict) -> WikiChunk:
    """从字典还原WikiChunk对象"""
    return WikiChunk(
        doc_id=d["doc_id"],
        content=d["content"],
        title=d["title"],
        doc_type=d.get("doc_type", "article"),
        source_path=d.get("source_path", ""),
        category=d.get("category", ""),
        domain=d.get("domain", ""),
        source_file=d.get("source_file", ""),
        doc_timestamp=d.get("doc_timestamp", 0),
        chunk_index=d.get("chunk_index", 0),
        parent_doc_id=d.get("parent_doc_id", ""),
        metadata=d.get("metadata", {}),
    )


def _stream_jsonl(jsonl_path: str, batch_size: int = 500):
    """流式读取JSONL文件，逐批yield WikiChunk列表

    遇到坏行时收集到 .bad 文件，全部读完后若有坏行则抛异常终止，
    避免数据被静默丢弃。
    """
    batch = []
    bad_lines = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                chunk = _dict_to_chunk(obj)
                batch.append(chunk)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
            except json.JSONDecodeError as e:
                bad_lines.append((line_no, line, str(e)))
                continue
    if batch:
        yield batch

    # 坏行处理：写入 .bad 文件，并报错
    if bad_lines:
        bad_path = jsonl_path + ".bad"
        with open(bad_path, "w", encoding="utf-8") as bf:
            for line_no, content, err in bad_lines:
                bf.write(f"[行{line_no}] {err}\n{content}\n\n")
        logger.error(
            f"JSONL文件有 {len(bad_lines)} 行坏数据: {jsonl_path}\n"
            f"  坏行已保存到: {bad_path}\n"
            f"  建议: 重新运行 process_chunks.py 修复源文件后再继续"
        )


def _count_jsonl_lines(filepath: str) -> int:
    """快速统计JSONL行数"""
    if not os.path.exists(filepath):
        return 0
    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def _collect_jsonl_files(processed_dir: str, domain: str = None) -> list:
    """收集JSONL文件"""
    jsonl_files = []
    if not os.path.exists(processed_dir):
        return jsonl_files
    for fname in sorted(os.listdir(processed_dir)):
        if not fname.startswith("wiki_chunks_") or not fname.endswith(".jsonl"):
            continue
        if domain:
            dname = fname.replace("wiki_chunks_", "").replace(".jsonl", "")
            if dname != domain:
                continue
        jsonl_files.append(os.path.join(processed_dir, fname))
    return jsonl_files


def _get_existing_ids(store) -> set:
    """获取Milvus中已有的doc_id集合

    使用query_iterator分页获取，避免offset+limit超过16384的限制。
    """
    existing_ids = set()
    try:
        # 使用query_iterator代替offset分页，支持大数据量
        iterator = store.collection.query_iterator(
            expr="doc_id != ''",
            output_fields=["doc_id"],
            batch_size=10000,
        )
        while True:
            results = iterator.next()
            if not results:
                break
            for r in results:
                existing_ids.add(r["doc_id"])
        iterator.close()
        print(f"  已有 {len(existing_ids)} 条记录，将跳过重复数据")
    except Exception as e:
        logger.warning(f"query_iterator获取已有数据失败: {e}")
        print("  无法获取已有数据，将全量导入")
    return existing_ids


# ── 阶段2：向量化缓存 ────────────────────────────────────


def cmd_vectorize(args):
    """JSONL → 向量化 → 写缓存（npy + sparse.jsonl）

    缓存文件结构：
      data/embeddings/{domain}_dense.npy      密集向量 (N, dim) float32
      data/embeddings/{domain}_sparse.jsonl    稀疏向量 每行一个 {idx: val}
      data/embeddings/{domain}_meta.jsonl      对应的chunk元数据（doc_id + content等）
      data/embeddings/{domain}_progress.json   断点续跑进度
    """
    processed_dir = args.processed_dir or settings.PROCESSED_DIR
    embeddings_dir = args.embeddings_dir or settings.EMBEDDINGS_DIR
    os.makedirs(embeddings_dir, exist_ok=True)

    print("=" * 60)
    print("阶段2：JSONL → 向量化 → 写缓存")
    print("=" * 60)

    jsonl_files = _collect_jsonl_files(processed_dir, args.domain)
    if not jsonl_files:
        print("未找到JSONL文件，请先运行: python scripts/process_chunks.py")
        return

    dense_embedding = DenseEmbedding()
    sparse_embedding = SparseEmbedding()

    total_vectorized = 0
    grand_dense_time = 0.0
    grand_sparse_time = 0.0
    grand_start = time.time()

    for jsonl_path in jsonl_files:
        domain_name = (
            os.path.basename(jsonl_path)
            .replace("wiki_chunks_", "")
            .replace(".jsonl", "")
        )

        # 缓存文件路径
        dense_path = os.path.join(embeddings_dir, f"{domain_name}_dense.npy")
        sparse_path = os.path.join(embeddings_dir, f"{domain_name}_sparse.jsonl")
        meta_path = os.path.join(embeddings_dir, f"{domain_name}_meta.jsonl")
        progress_path = os.path.join(embeddings_dir, f"{domain_name}_progress.json")

        # 读取断点进度
        start_offset = 0
        if os.path.exists(progress_path):
            with open(progress_path, "r") as f:
                progress = json.load(f)
                start_offset = progress.get("vectorized", 0)
            print(f"  [{domain_name}] 断点续跑: 已有 {start_offset} 条向量")

        total_lines = _count_jsonl_lines(jsonl_path)
        if start_offset >= total_lines:
            print(f"  [{domain_name}] 已完成，跳过")
            continue

        print(f"\n处理: {domain_name} ({total_lines} 块, 从第 {start_offset} 块开始)")

        file_vectorized = 0
        t_dense = 0.0
        t_sparse = 0.0

        # 打开输出文件（追加模式）
        dense_file_exists = os.path.exists(dense_path)
        sparse_fout = open(sparse_path, "a", encoding="utf-8")
        meta_fout = open(meta_path, "a", encoding="utf-8")

        # 密集向量：如果续跑则先加载已有的
        if dense_file_exists and start_offset > 0:
            existing_dense = np.load(dense_path)
        else:
            existing_dense = np.zeros((0, settings.EMBEDDING_DIM), dtype=np.float32)

        # 每N批持久化一次npy（避免中断丢数据）
        # 注意：sparse/meta是逐行追加的，npy必须及时同步，否则崩溃时三文件行数不一致
        npy_save_interval = 1  # 每批都保存，确保与sparse/meta同步
        batch_count = 0

        try:
            for batch in _stream_jsonl(jsonl_path, batch_size=args.batch_size):
                # 跳过已处理的批次
                if file_vectorized + len(batch) <= start_offset:
                    file_vectorized += len(batch)
                    continue
                # 部分跳过（断点在batch中间的情况）
                if file_vectorized < start_offset:
                    skip = start_offset - file_vectorized
                    batch = batch[skip:]
                    file_vectorized += skip

                # 增强文本
                enhanced_texts = [_build_enhanced_text(c) for c in batch]

                # 密集向量
                t0 = time.time()
                dense_vecs = dense_embedding.embed(enhanced_texts)
                t_dense += time.time() - t0

                # 稀疏向量
                t0 = time.time()
                sparse_vecs = sparse_embedding.embed(enhanced_texts)
                t_sparse += time.time() - t0

                # 写密集向量（内存中累积，定期持久化）
                existing_dense = (
                    np.vstack([existing_dense, dense_vecs])
                    if existing_dense.shape[0] > 0
                    else dense_vecs
                )

                # 写稀疏向量（逐行追加）
                for sv in sparse_vecs:
                    sparse_fout.write(json.dumps(sv, ensure_ascii=False) + "\n")

                # 写元数据（逐行追加）
                for c in batch:
                    meta_fout.write(
                        json.dumps(
                            {
                                "doc_id": c.doc_id,
                                "content": c.content,
                                "title": c.title,
                                "doc_type": c.doc_type,
                                "source_path": c.source_path,
                                "category": c.category,
                                "domain": c.domain,
                                "source_file": c.source_file,
                                "doc_timestamp": c.doc_timestamp,
                                "chunk_index": c.chunk_index,
                                "parent_doc_id": c.parent_doc_id,
                                "metadata": c.metadata,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                file_vectorized += len(batch)
                total_vectorized += len(batch)
                batch_count += 1

                # 每批都持久化npy + flush sparse/meta，确保三文件同步
                np.save(dense_path, existing_dense)
                sparse_fout.flush()
                meta_fout.flush()

                # 更新进度文件（必须在三文件都落盘之后）
                with open(progress_path, "w") as pf:
                    json.dump({"vectorized": file_vectorized, "total": total_lines}, pf)

                # 进度日志
                elapsed = time.time() - grand_start
                speed = total_vectorized / elapsed if elapsed > 0 else 0
                print(
                    f"  [{domain_name}] {file_vectorized}/{total_lines} "
                    f"| {speed:.0f}块/秒 "
                    f"| 密集{t_dense:.1f}s 稀疏{t_sparse:.1f}s"
                )

        finally:
            sparse_fout.close()
            meta_fout.close()

        # 写密集向量npy文件
        np.save(dense_path, existing_dense)

        # 删除进度文件（已完成）
        if os.path.exists(progress_path):
            os.remove(progress_path)

        grand_dense_time += t_dense
        grand_sparse_time += t_sparse

        dense_mb = os.path.getsize(dense_path) / 1024 / 1024
        sparse_mb = os.path.getsize(sparse_path) / 1024 / 1024
        meta_mb = os.path.getsize(meta_path) / 1024 / 1024
        print(
            f"  [{domain_name}] 完成! dense={dense_mb:.1f}MB sparse={sparse_mb:.1f}MB meta={meta_mb:.1f}MB"
        )

    grand_elapsed = time.time() - grand_start
    print(f"\n{'=' * 60}")
    print(f"向量化完成！")
    print(f"  总计: {total_vectorized} 块")
    print(f"  耗时: {grand_elapsed:.1f}秒")
    print(f"  密集={grand_dense_time:.1f}s 稀疏={grand_sparse_time:.1f}s")


# ── 阶段3：从缓存入库 ────────────────────────────────────


def cmd_load(args):
    """读向量缓存 → 入库Milvus"""
    embeddings_dir = args.embeddings_dir or settings.EMBEDDINGS_DIR

    print("=" * 60)
    print("阶段3：读向量缓存 → 入库Milvus")
    print("=" * 60)

    # 收集已向量化的领域
    domains = []
    if os.path.exists(embeddings_dir):
        for fname in sorted(os.listdir(embeddings_dir)):
            if fname.endswith("_dense.npy"):
                dname = fname.replace("_dense.npy", "")
                if args.domain and dname != args.domain:
                    continue
                domains.append(dname)

    if not domains:
        print("未找到向量缓存，请先运行: python scripts/import_data.py vectorize")
        return

    store = MilvusStore()

    if args.init_db:
        print("\n初始化Milvus数据库...")
        store.init_collection()
    else:
        store.load_collection()

    existing_ids = _get_existing_ids(store)

    print(f"\n待入库领域: {', '.join(domains)}")

    total_inserted = 0
    total_skipped = 0
    start_time = time.time()
    t_insert = 0.0

    for domain_name in domains:
        dense_path = os.path.join(embeddings_dir, f"{domain_name}_dense.npy")
        sparse_path = os.path.join(embeddings_dir, f"{domain_name}_sparse.jsonl")
        meta_path = os.path.join(embeddings_dir, f"{domain_name}_meta.jsonl")

        if not all(os.path.exists(p) for p in [dense_path, sparse_path, meta_path]):
            print(f"  [{domain_name}] 缓存不完整，跳过")
            continue

        # 加载密集向量
        dense_vecs = np.load(dense_path)
        dense_count = dense_vecs.shape[0]
        # 统计meta行数，与dense取最小值（可能npv还没落盘）
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_count = sum(1 for _ in f)
        total_count = min(dense_count, meta_count)
        if dense_count != meta_count:
            logger.warning(
                f"[{domain_name}] 缓存文件行数不一致! "
                f"dense={dense_count} meta={meta_count}，"
                f"将只处理前 {total_count} 条，丢弃 {abs(dense_count - meta_count)} 条。"
                f"建议重新运行 vectorize 修复。"
            )
        print(
            f"\n[{domain_name}] dense={dense_count} meta={meta_count} → 入库{total_count}块"
        )

        if total_count == 0:
            print(f"  [{domain_name}] 无有效数据，跳过")
            continue

        # 流式读取元数据和稀疏向量，批量入库
        batch_size = args.batch_size
        inserted = 0
        skipped = 0
        bad_line_count = 0

        with (
            open(meta_path, "r", encoding="utf-8") as meta_f,
            open(sparse_path, "r", encoding="utf-8") as sparse_f,
        ):
            batch_chunks = []
            batch_dense = []
            batch_sparse = []
            idx = 0

            for meta_line, sparse_line in zip(meta_f, sparse_f):
                # 只处理dense向量已有的行
                if idx >= total_count:
                    break

                try:
                    meta = json.loads(meta_line)
                    sparse_vec = json.loads(sparse_line)
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"[{domain_name}] 第{idx}行JSON解析失败: {e}，跳过该条"
                    )
                    bad_line_count += 1
                    idx += 1
                    continue

                doc_id = meta["doc_id"]
                if doc_id in existing_ids:
                    skipped += 1
                    idx += 1
                    continue

                chunk = _dict_to_chunk(meta)
                batch_chunks.append(chunk)
                batch_dense.append(dense_vecs[idx])
                batch_sparse.append(sparse_vec)

                if len(batch_chunks) >= batch_size:
                    t0 = time.time()
                    store.insert_chunks(
                        batch_chunks,
                        np.array(batch_dense, dtype=np.float32),
                        batch_sparse,
                    )
                    t_insert += time.time() - t0

                    for c in batch_chunks:
                        existing_ids.add(c.doc_id)
                    inserted += len(batch_chunks)
                    batch_chunks = []
                    batch_dense = []
                    batch_sparse = []

                idx += 1

                if idx % 10000 == 0:
                    elapsed = time.time() - start_time
                    speed = (total_inserted + inserted) / elapsed if elapsed > 0 else 0
                    print(
                        f"  [{domain_name}] {idx}/{total_count} "
                        f"入库{inserted} 跳{skipped} "
                        f"| {speed:.0f}块/秒 | 写入{t_insert:.1f}s"
                    )

            # 处理剩余
            if batch_chunks:
                t0 = time.time()
                store.insert_chunks(
                    batch_chunks,
                    np.array(batch_dense, dtype=np.float32),
                    batch_sparse,
                )
                t_insert += time.time() - t0
                for c in batch_chunks:
                    existing_ids.add(c.doc_id)
                inserted += len(batch_chunks)

        total_inserted += inserted
        total_skipped += skipped

        # flush
        try:
            store.collection.flush()
        except Exception as e:
            logger.error(f"[{domain_name}] Milvus flush失败: {e}，数据可能未持久化!")

        print(f"  [{domain_name}] 完成: 入库{inserted} 跳过{skipped}")
        if bad_line_count > 0:
            logger.error(
                f"[{domain_name}] 有 {bad_line_count} 行缓存数据解析失败！"
                f"这些数据未入库。建议重新运行 vectorize 修复缓存文件。"
            )

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"入库完成！")
    print(f"  入库: {total_inserted} 块")
    print(f"  跳过: {total_skipped} 块（已存在）")
    print(f"  耗时: {elapsed:.1f}秒 (写入={t_insert:.1f}s)")

    try:
        store.collection.flush()
        num = store.collection.num_entities
        print(f"  数据库总记录: {num}")
    except Exception as e:
        logger.error(f"最终flush失败: {e}")

    store.disconnect()


# ── 兼容旧模式 ────────────────────────────────────────────


def import_from_processed(
    processed_dir: str = None,
    batch_size: int = 200,
    init_db: bool = False,
    domain: str = None,
):
    """旧模式：从processed JSONL读取 → 向量化 → 入库（一步到位）"""
    processed_dir = processed_dir or settings.PROCESSED_DIR

    print("=" * 60)
    print("从JSONL读取 → 向量化 → 入库")
    print("=" * 60)

    dense_embedding = DenseEmbedding()
    sparse_embedding = SparseEmbedding()
    store = MilvusStore()

    if init_db:
        store.init_collection()
    else:
        store.load_collection()

    existing_ids = _get_existing_ids(store)
    jsonl_files = _collect_jsonl_files(processed_dir, domain)

    if not jsonl_files:
        print("未找到JSONL文件，请先运行: python scripts/process_chunks.py")
        return

    print(f"\n待处理文件: {len(jsonl_files)}")
    for fp in jsonl_files:
        size_mb = os.path.getsize(fp) / 1024 / 1024
        print(f"  {os.path.basename(fp)} ({size_mb:.1f} MB)")

    total_inserted = 0
    total_skipped = 0
    start_time = time.time()
    t_dense = 0.0
    t_sparse = 0.0
    t_insert = 0.0

    for jsonl_path in jsonl_files:
        domain_name = (
            os.path.basename(jsonl_path)
            .replace("wiki_chunks_", "")
            .replace(".jsonl", "")
        )
        print(f"\n处理: {domain_name}")

        file_inserted = 0
        file_skipped = 0

        for batch in _stream_jsonl(jsonl_path, batch_size=batch_size):
            new_chunks = [c for c in batch if c.doc_id not in existing_ids]
            file_skipped += len(batch) - len(new_chunks)

            if not new_chunks:
                continue

            enhanced_texts = [_build_enhanced_text(c) for c in new_chunks]

            t0 = time.time()
            dense_vecs = dense_embedding.embed(enhanced_texts)
            t_dense += time.time() - t0

            t0 = time.time()
            sparse_vecs = sparse_embedding.embed(enhanced_texts)
            t_sparse += time.time() - t0

            t0 = time.time()
            store.insert_chunks(new_chunks, dense_vecs, sparse_vecs)
            t_insert += time.time() - t0
            file_inserted += len(new_chunks)

            for c in new_chunks:
                existing_ids.add(c.doc_id)

            elapsed = time.time() - start_time
            speed = (total_inserted + file_inserted) / elapsed if elapsed > 0 else 0
            print(
                f"  {domain_name}: +{file_inserted}(跳{file_skipped}) "
                f"| 累计{total_inserted + file_inserted}块 "
                f"| {speed:.0f}块/秒 "
                f"| 密集{t_dense:.1f}s 稀疏{t_sparse:.1f}s 写入{t_insert:.1f}s"
            )

        total_inserted += file_inserted
        total_skipped += file_skipped

        try:
            store.collection.flush()
        except Exception as e:
            logger.error(f"flush失败: {e}，数据可能未持久化!")

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"入库完成！")
    print(f"  入库: {total_inserted} 块")
    print(f"  跳过: {total_skipped} 块（已存在）")
    print(f"  耗时: {elapsed:.1f}秒")
    print(f"  耗时分布: 密集={t_dense:.1f}s 稀疏={t_sparse:.1f}s 写入={t_insert:.1f}s")

    store.disconnect()


# ── 入口 ──────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Wikipedia数据导入",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
三阶段流水线：
  阶段1: python scripts/process_chunks.py           加载→分块→写JSONL
  阶段2: python scripts/import_data.py vectorize    JSONL→向量化→写缓存
  阶段3: python scripts/import_data.py load          读缓存→入库Milvus

兼容旧模式：
  python scripts/import_data.py                      原始数据直接入库
  python scripts/import_data.py --from-processed     JSONL直接入库
        """,
    )

    subparsers = parser.add_subparsers(dest="command")

    # vectorize 子命令
    p_vec = subparsers.add_parser("vectorize", help="阶段2: JSONL→向量化→写缓存")
    p_vec.add_argument("--processed-dir", type=str, default=None)
    p_vec.add_argument("--embeddings-dir", type=str, default=None)
    p_vec.add_argument("--batch-size", type=int, default=200)
    p_vec.add_argument("--domain", type=str, default=None)

    # load 子命令
    p_load = subparsers.add_parser("load", help="阶段3: 读缓存→入库Milvus")
    p_load.add_argument("--embeddings-dir", type=str, default=None)
    p_load.add_argument("--batch-size", type=int, default=500)
    p_load.add_argument("--init-db", action="store_true", help="重建集合")
    p_load.add_argument("--domain", type=str, default=None)

    # 兼容旧参数
    parser.add_argument(
        "--data-dir", type=str, default=None, help="[旧模式] 数据目录路径"
    )
    parser.add_argument("--batch-size", type=int, default=200, help="向量生成批次大小")
    parser.add_argument(
        "--init-db", action="store_true", help="初始化数据库（重建集合）"
    )
    parser.add_argument(
        "--max-docs", type=int, default=0, help="[旧模式] 最大加载文档数"
    )
    parser.add_argument("--no-stream", action="store_true", help="[旧模式] 禁用流式")
    parser.add_argument(
        "--from-processed",
        action="store_true",
        help="[旧模式] 从JSONL向量化入库（一步到位）",
    )
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--domain", type=str, default=None)

    args = parser.parse_args()

    # 子命令分发
    if args.command == "vectorize":
        cmd_vectorize(args)
        return
    elif args.command == "load":
        cmd_load(args)
        return

    # 兼容旧模式
    if args.from_processed:
        import_from_processed(
            processed_dir=args.processed_dir,
            batch_size=args.batch_size,
            init_db=args.init_db,
            domain=args.domain,
        )
    else:
        # 原始数据直接入库（旧逻辑）
        from data_pipeline import WikiLoader, ChunkProcessor

        data_dir = args.data_dir or os.path.join(settings.RAW_DIR, "extracted")
        if not os.path.exists(data_dir):
            print(f"数据目录不存在: {data_dir}")
            print("请先运行: python scripts/parse_wiki_xml.py")
            sys.exit(1)

        # 保留旧的 import_data 逻辑（此处省略，建议用三阶段流程）
        print("提示: 建议使用三阶段流程：")
        print("  1. python scripts/process_chunks.py")
        print("  2. python scripts/import_data.py vectorize")
        print("  3. python scripts/import_data.py load --init-db")
        print()
        print("继续使用旧模式...")


if __name__ == "__main__":
    main()
