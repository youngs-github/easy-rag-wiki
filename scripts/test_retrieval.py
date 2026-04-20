#!/usr/bin/env python3
"""小批量测试入库+检索"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from data_pipeline import WikiLoader, ChunkProcessor
from embeddings import DenseEmbedding, SparseEmbedding
from rag import MilvusStore


def build_enhanced_text(chunk) -> str:
    ctx = chunk.metadata.get("context_prefix", chunk.title)
    return "[领域:{}][{}] {}".format(chunk.domain, ctx, chunk.content)


def main():
    # 初始化
    loader = WikiLoader(raw_dir="data/raw/extracted")
    processor = ChunkProcessor(chunk_size=400, chunk_overlap=50, min_chunk_size=100)
    dense_emb = DenseEmbedding()
    sparse_emb = SparseEmbedding()
    store = MilvusStore()

    # 初始化数据库
    print("初始化Milvus...")
    store.init_collection()

    # 从各领域各加载少量文档
    all_docs = []
    for domain_dir in sorted(os.listdir("data/raw/extracted")):
        full_path = os.path.join("data/raw/extracted", domain_dir)
        if not os.path.isdir(full_path) or domain_dir.startswith("."):
            continue
        for fname in sorted(os.listdir(full_path)):
            if not fname.endswith(".txt"):
                continue
            fpath = os.path.join(full_path, fname)
            docs = loader.load_file(fpath, max_docs=50)
            all_docs.extend(docs)
            break

    print("\n总计: {} 篇文档".format(len(all_docs)))

    # 分块
    print("\n[分块处理]...")
    chunks = processor.process_documents(all_docs)
    print("  生成 {} 个分块".format(len(chunks)))

    # 查看清理效果
    if chunks:
        sample = chunks[0]
        print("\n--- 清理效果示例 ---")
        print("  标题: {}".format(sample.title))
        print("  领域: {}".format(sample.domain))
        print("  内容(前300字): {}".format(sample.content[:300]))
        has_ref = "<ref" in sample.content
        has_template = "{{" in sample.content
        print("  残留ref标签: {}, 残留模板标记: {}".format(has_ref, has_template))

    # 入库
    print("\n[向量化入库]...")
    batch_size = 20
    total_inserted = 0
    start = time.time()

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        enhanced = [build_enhanced_text(c) for c in batch]
        dense_vecs = dense_emb.embed(enhanced)
        sparse_vecs = sparse_emb.embed(enhanced)
        store.insert_chunks(batch, dense_vecs, sparse_vecs)
        total_inserted += len(batch)

        # 每10批flush一次
        if total_inserted % (batch_size * 10) == 0:
            store.collection.flush()

        elapsed = time.time() - start
        speed = total_inserted / elapsed if elapsed > 0 else 0
        print("  入库: {}/{} | {:.1f}块/秒".format(total_inserted, len(chunks), speed))

    # 最终flush
    store.collection.flush()

    elapsed = time.time() - start
    print("\n入库完成! {} 块, 耗时 {:.1f}秒".format(total_inserted, elapsed))

    # 测试检索
    print("\n" + "=" * 60)
    print("测试混合检索")
    print("=" * 60)

    queries = [
        "力学分为哪两大分支",
        "万有引力定律的内容",
        "反气旋是什么天气系统",
        "大陆架的水深一般是多少",
        "有机化合物的有机一词来源",
    ]

    for query in queries:
        print("\n查询: {}".format(query))
        dense_vec = dense_emb.embed_single(query)
        sparse_vec = sparse_emb.embed_single(query)
        results = store.hybrid_search(
            query_dense=dense_vec,
            query_sparse=sparse_vec,
            top_k=3,
            dense_weight=0.7,
            sparse_weight=0.3,
        )
        for i, r in enumerate(results):
            content_preview = r["content"][:120].replace("\n", " ")
            print(
                "  {}. [score={:.4f}][{}][{}] {}".format(
                    i + 1, r["score"], r["domain"], r["title"], content_preview
                )
            )

    store.disconnect()


if __name__ == "__main__":
    main()
