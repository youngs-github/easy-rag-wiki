"""Milvus向量存储模块

支持IVF_FLAT + SPARSE_INVERTED_INDEX索引，
混合检索（WeightedRanker合并密集+稀疏结果）。
"""

from typing import List, Dict, Any, Optional
from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility,
)
import logging
import numpy as np
from scipy.sparse import csr_matrix

from config.settings import settings
from data_pipeline.chunk_processor import WikiChunk

logger = logging.getLogger(__name__)


class MilvusStore:
    """Milvus向量存储，支持混合检索"""

    def __init__(self):
        self.host = settings.MILVUS_HOST
        self.port = settings.MILVUS_PORT
        self.collection_name = settings.MILVUS_COLLECTION_NAME
        self.dense_dim = settings.EMBEDDING_DIM
        self.collection: Optional[Collection] = None
        self._connected = False

    def connect(self):
        """连接到Milvus"""
        if not self._connected:
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port,
            )
            self._connected = True
            logger.info(f"已连接到Milvus: {self.host}:{self.port}")

    def disconnect(self):
        """断开连接"""
        if self._connected:
            connections.disconnect("default")
            self._connected = False

    def _create_collection(self) -> Collection:
        """创建Milvus Collection

        字段设计依据 requirement.md 中的 Milvus Collection 设计
        """
        fields = [
            FieldSchema(
                name="doc_id", dtype=DataType.VARCHAR, max_length=64, is_primary=True
            ),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            # 密集向量
            FieldSchema(
                name="dense_embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dense_dim
            ),
            # 稀疏向量
            FieldSchema(name="sparse_embedding", dtype=DataType.SPARSE_FLOAT_VECTOR),
            # 元数据
            FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="source_path", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="domain", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="doc_timestamp", dtype=DataType.INT64),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
        ]

        schema = CollectionSchema(fields=fields, description="Wiki百科文档集合")
        collection = Collection(name=self.collection_name, schema=schema)

        # IVF_FLAT 密集向量索引
        dense_index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": settings.IVF_NLIST},
        }
        collection.create_index(
            field_name="dense_embedding", index_params=dense_index_params
        )

        # SPARSE_INVERTED_INDEX 稀疏向量索引
        sparse_index_params = {
            "metric_type": "IP",
            "index_type": "SPARSE_INVERTED_INDEX",
            "params": {"drop_ratio_build": 0.2},
        }
        collection.create_index(
            field_name="sparse_embedding", index_params=sparse_index_params
        )

        logger.info(f"集合已创建: {self.collection_name}")
        return collection

    def init_collection(self):
        """初始化集合（创建+加载）"""
        self.connect()

        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)

        self.collection = self._create_collection()
        self.collection.load()
        logger.info(f"集合已加载: {self.collection_name}")

    def load_collection(self):
        """加载已存在的集合"""
        self.connect()

        if utility.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)
            self.collection.load()
        else:
            raise ValueError(f"集合不存在: {self.collection_name}")

    def _sparse_dicts_to_milvus(
        self, sparse_dicts: List[Dict[int, float]]
    ) -> csr_matrix:
        """将稀疏向量字典列表转换为scipy.sparse格式"""
        if not sparse_dicts:
            return csr_matrix((0, settings.SPARSE_DIM))

        rows, cols, data = [], [], []
        for row_idx, sparse_dict in enumerate(sparse_dicts):
            if sparse_dict:
                for col_idx, value in sparse_dict.items():
                    rows.append(row_idx)
                    cols.append(col_idx)
                    data.append(float(value))

        if not data:
            return csr_matrix((len(sparse_dicts), settings.SPARSE_DIM))

        return csr_matrix(
            (data, (rows, cols)), shape=(len(sparse_dicts), settings.SPARSE_DIM)
        )

    def _single_sparse_to_milvus(self, sparse_dict: Dict[int, float]) -> csr_matrix:
        """将单个稀疏向量字典转换为scipy.sparse格式"""
        if not sparse_dict:
            return csr_matrix((1, settings.SPARSE_DIM))

        cols, data = [], []
        for col_idx, value in sparse_dict.items():
            cols.append(col_idx)
            data.append(float(value))

        return csr_matrix(
            (data, ([0] * len(cols), cols)), shape=(1, settings.SPARSE_DIM)
        )

    def insert_chunks(
        self,
        chunks: List[WikiChunk],
        dense_vectors: np.ndarray,
        sparse_vectors: List[Dict[int, float]],
    ):
        """插入分块数据"""
        if not self.collection:
            self.load_collection()

        sparse_matrix = self._sparse_dicts_to_milvus(sparse_vectors)

        data = [
            [c.doc_id for c in chunks],
            [c.content for c in chunks],
            dense_vectors.tolist()
            if isinstance(dense_vectors, np.ndarray)
            else dense_vectors,
            sparse_matrix,
            [c.doc_type for c in chunks],
            [c.source_path for c in chunks],
            [c.title for c in chunks],
            [c.category for c in chunks],
            [c.domain for c in chunks],
            [c.source_file for c in chunks],
            [c.doc_timestamp for c in chunks],
            [c.chunk_index for c in chunks],
        ]

        self.collection.insert(data)
        # 不每次flush，由调用方定期flush

    def hybrid_search(
        self,
        query_dense: np.ndarray,
        query_sparse: Dict[int, float],
        top_k: int = 10,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        filter_expr: str = None,
        enable_sparse: bool = True,
    ) -> List[Dict[str, Any]]:
        """混合检索（密集+稀疏）"""
        from pymilvus import AnnSearchRequest, WeightedRanker

        if not self.collection:
            self.load_collection()

        # 密集向量搜索请求
        dense_search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": settings.IVF_NPROBE},
        }
        dense_req = AnnSearchRequest(
            data=[query_dense.tolist()],
            anns_field="dense_embedding",
            param=dense_search_params,
            limit=top_k * 2,
            expr=filter_expr,
        )

        reqs = [dense_req]
        ranker = None

        # 稀疏向量搜索请求（支持动态开关）
        if enable_sparse and settings.SPARSE_ENABLED:
            sparse_search_params = {
                "metric_type": "IP",
                "params": {"drop_ratio_search": 0.2},
            }
            sparse_req = AnnSearchRequest(
                data=self._single_sparse_to_milvus(query_sparse),
                anns_field="sparse_embedding",
                param=sparse_search_params,
                limit=top_k * 2,
                expr=filter_expr,
            )
            reqs.append(sparse_req)
            ranker = WeightedRanker(dense_weight, sparse_weight)

        # 执行混合搜索
        results = self.collection.hybrid_search(
            reqs=reqs,
            rerank=ranker,
            limit=top_k,
            output_fields=[
                "doc_id",
                "content",
                "title",
                "doc_type",
                "source_path",
                "category",
                "domain",
                "source_file",
                "doc_timestamp",
                "chunk_index",
            ],
        )

        # 解析结果
        # Milvus WeightedRanker 返回的 score 是加权值，范围不确定
        # 需要归一化：用 min-max 将分数映射到 0~1
        search_results = []
        raw_scores = []
        for hits in results:
            for hit in hits:
                raw_scores.append(hit.score)
                search_results.append(
                    {
                        "doc_id": hit.entity.get("doc_id"),
                        "content": hit.entity.get("content"),
                        "title": hit.entity.get("title"),
                        "doc_type": hit.entity.get("doc_type"),
                        "source_path": hit.entity.get("source_path"),
                        "category": hit.entity.get("category"),
                        "domain": hit.entity.get("domain"),
                        "source_file": hit.entity.get("source_file"),
                        "doc_timestamp": hit.entity.get("doc_timestamp"),
                        "chunk_index": hit.entity.get("chunk_index"),
                        "score": hit.score,
                    }
                )

        # Min-Max 归一化：拉开分数区分度
        if raw_scores:
            min_s = min(raw_scores)
            max_s = max(raw_scores)
            range_s = max_s - min_s
            if range_s > 0:
                for r in search_results:
                    r["score"] = (r["score"] - min_s) / range_s
            else:
                # 所有分数相同，全部给0.5
                for r in search_results:
                    r["score"] = 0.5

        return search_results

    def get_domains(self) -> List[str]:
        """获取所有领域"""
        if not self.collection:
            self.load_collection()

        results = self.collection.query(
            expr="domain != ''",
            output_fields=["domain"],
            limit=10000,
        )
        domains = list(set(r["domain"] for r in results))
        return sorted(domains)

    def sample_by_domain(
        self,
        domain: str,
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        """按领域采样文档"""
        if not self.collection:
            self.load_collection()

        results = self.collection.query(
            expr=f'domain == "{domain}"',
            output_fields=["doc_id", "content", "title", "domain", "category"],
            limit=limit,
        )
        return results

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        if not self.collection:
            self.load_collection()

        self.collection.flush()
        stats = self.collection.num_entities

        domains = self.get_domains()
        domain_counts = {}
        for domain in domains:
            results = self.collection.query(
                expr=f'domain == "{domain}"',
                output_fields=["count(*)"],
            )
            if results:
                domain_counts[domain] = results[0].get("count(*)", 0)
            else:
                domain_counts[domain] = 0

        return {
            "total_entities": stats,
            "domains": domains,
            "domain_counts": domain_counts,
        }
