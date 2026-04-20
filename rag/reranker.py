"""重排序模块

Cross-Encoder重排序（主策略）+ 加权平均值兜底（Fallback）。
"""

import threading
from typing import List, Dict, Any, Optional

import scipy.special

from config.settings import settings

# Cross-Encoder全局单例，避免并发时重复加载
_cross_encoder_instance: Optional[Any] = None
_cross_encoder_lock = threading.Lock()


class CrossEncoderReranker:
    """Cross-Encoder重排序器

    使用BAAI/bge-reranker-v2-m3模型对检索结果进行精排。
    """

    def __init__(self, model: str = None):
        self.model_name = model or settings.CROSS_ENCODER_MODEL
        self.max_length = settings.CROSS_ENCODER_MAX_LENGTH

    @property
    def cross_encoder(self):
        """延迟加载Cross-Encoder模型（全局单例，线程安全）"""
        global _cross_encoder_instance
        if _cross_encoder_instance is None:
            with _cross_encoder_lock:
                if _cross_encoder_instance is None:
                    import os

                    if settings.HF_ENDPOINT:
                        os.environ["HF_ENDPOINT"] = settings.HF_ENDPOINT

                    from sentence_transformers import CrossEncoder

                    print(f"加载Cross-Encoder模型: {self.model_name}")
                    _cross_encoder_instance = CrossEncoder(
                        self.model_name, max_length=self.max_length
                    )
        return _cross_encoder_instance

    def warmup(self):
        """预热模型，在服务启动时调用，避免首次查询冷启动"""
        _ = self.cross_encoder
        print("Cross-Encoder模型预热完成")

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """对文档进行Cross-Encoder重排序"""
        if not documents:
            return []

        # 准备query-document pairs
        pairs = []
        for doc in documents:
            content = doc.get("content", "")
            if len(content) > 500:
                content = content[:500]
            pairs.append([query, content])

        try:
            # predict 本身是只读推理，无需全局锁；锁仅在模型加载时使用
            scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
            normalized_scores = scipy.special.expit(scores)
        except Exception as e:
            print(f"Cross-Encoder重排序失败: {e}")
            return self._fallback_rerank(documents, top_k)

        # 按分数排序
        scored_docs = list(enumerate(normalized_scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, rerank_score in scored_docs:
            doc = documents[idx].copy()
            doc["rerank_score"] = float(rerank_score)
            doc["rerank_source"] = "cross_encoder"
            results.append(doc)

        return results

    def _fallback_rerank(
        self,
        documents: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Cross-Encoder不可用时的降级策略"""
        return WeightedFallbackReranker().rerank("", documents, top_k)


class WeightedFallbackReranker:
    """加权平均值兜底重排序器

    直接按混合检索返回的 score 排序。
    """

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """基于原始检索分数的重排序

        混合检索返回的 score 已经是 WeightedRanker 合并后的分数，
        直接按 score 排序即可。
        """
        if not documents:
            return []

        scored_docs = []
        for i, doc in enumerate(documents):
            # 混合检索的 score 已经是密集+稀疏的加权合并分数
            final_score = doc.get("score", 0.0)
            scored_docs.append((i, final_score))

        scored_docs.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scored_docs:
            doc = documents[idx].copy()
            doc["rerank_score"] = float(score)
            doc["rerank_source"] = "weighted_fallback"
            results.append(doc)

        return results
