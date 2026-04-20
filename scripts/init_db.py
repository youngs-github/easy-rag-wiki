#!/usr/bin/env python3
"""初始化Milvus数据库

创建Collection和索引。
"""

import os
import sys
import argparse

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from rag import MilvusStore


def main():
    parser = argparse.ArgumentParser(description="初始化Milvus数据库")
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重建（删除已有集合）",
    )

    args = parser.parse_args()

    print("=" * 50)
    print("初始化Milvus数据库")
    print("=" * 50)

    store = MilvusStore()
    store.init_collection()

    print("\n初始化完成！")
    print(f"  集合名称: {settings.MILVUS_COLLECTION_NAME}")
    print(f"  密集向量维度: {settings.EMBEDDING_DIM}")
    print(f"  索引类型: IVF_FLAT (nlist={settings.IVF_NLIST})")
    print(f"  稀疏向量索引: SPARSE_INVERTED_INDEX")

    print("\n可以运行以下命令导入数据:")
    print("  python scripts/import_data.py --data-dir data/processed")


if __name__ == "__main__":
    main()
