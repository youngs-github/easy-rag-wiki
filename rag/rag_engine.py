"""RAG查询引擎

主流程编排：
1. 用户输入 → 2. 查询改写 → 3. 向量化 →
4. 混合检索 → 5. 结果过滤 → 6. 重排序 → 7. 上下文精简 →
8. 生成回答 → 9. 语音合成（可选）
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
import re
import time

from config.settings import settings
from embeddings import DenseEmbedding, SparseEmbedding
from .milvus_store import MilvusStore
from .reranker import CrossEncoderReranker, WeightedFallbackReranker
from llm import get_local_llm, get_llm
from .query_rewriter import QueryRewriter, RewriteResult

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果"""

    doc_id: str
    content: str
    title: str
    domain: str
    category: str
    source_path: str
    score: float
    rerank_score: float = 0.0


@dataclass
class QueryResult:
    """查询结果"""

    query: str
    corrected_query: str
    expanded_queries: List[str]
    hyde_answer: str
    results: List[SearchResult]
    answer: str = ""
    audio_path: str = None
    metadata: Dict[str, Any] = None


class RAGEngine:
    """RAG查询引擎"""

    def __init__(self, use_cross_encoder: bool = True, use_remote_llm: bool = None):
        self.dense_embedding = DenseEmbedding()
        self.sparse_embedding = SparseEmbedding()
        self.store = MilvusStore()
        self.rewriter = QueryRewriter()
        # 本地LLM用于精简等轻量任务，远程LLM仅用于最终回答生成
        self.local_llm = get_local_llm()
        if use_remote_llm is None:
            use_remote_llm = settings.USE_REMOTE_LLM
        if use_remote_llm:
            self.llm = get_llm()
        else:
            self.llm = get_local_llm()

        # 选择重排序器
        if use_cross_encoder:
            self.reranker = CrossEncoderReranker()
        else:
            self.reranker = WeightedFallbackReranker()

        self._initialized = False
        self._tts_engine = None  # 延迟初始化，复用实例

    def initialize(self):
        """初始化引擎"""
        if not self._initialized:
            self.store.load_collection()
            # 预热Cross-Encoder模型，避免首次查询冷启动（约13s）
            if isinstance(self.reranker, CrossEncoderReranker):
                self.reranker.warmup()
            self._initialized = True
            logger.info("RAG引擎已初始化")

    def query(
        self,
        question: str,
        top_k: int = 5,
        enable_t2v: bool = True,
        enable_sparse: bool = True,
        generate_answer: bool = True,
        skip_compression: bool = False,
    ) -> QueryResult:
        """执行查询，完整流程"""

        if not self._initialized:
            self.initialize()

        start_time = time.time()
        timings = {}

        # Step 2: 查询改写（纠错 → 扩展 → HyDE）
        t0 = time.time()
        rewrite_result = self.rewriter.rewrite(question)
        timings["改写"] = time.time() - t0
        logger.info(f"纠错后查询: {rewrite_result.corrected_query}")
        logger.info(f"扩展查询: {rewrite_result.expanded_queries}")
        if rewrite_result.hyde_answer:
            logger.debug(f"HyDE预测: {rewrite_result.hyde_answer[:50]}...")
        logger.info(f"  [改写耗时: {timings['改写']:.2f}s]")

        # Step 3 & 4: 向量化 + 混合检索
        t0 = time.time()
        all_search_results = self._multi_query_search(
            rewrite_result, top_k, enable_sparse
        )
        timings["检索"] = time.time() - t0
        logger.info(f"  [检索耗时: {timings['检索']:.2f}s]")

        # Step 5: 结果过滤
        t0 = time.time()
        filtered_results = self._filter_results(all_search_results)
        timings["过滤"] = time.time() - t0

        # Step 6: 重排序（候选池上限 30 条，避免 rerank 延迟剧增）
        t0 = time.time()
        rerank_candidates = filtered_results[:30]
        reranked_results = self.reranker.rerank(
            query=rewrite_result.corrected_query,
            documents=rerank_candidates,
            top_k=top_k,
        )
        timings["重排序"] = time.time() - t0

        # Step 6.1: 按 rerank_score 过滤（阈值0.6，兜底0.4）
        all_reranked = reranked_results  # 全部打分结果（按rerank_score降序）
        reranked_results = [r for r in all_reranked if r.get("rerank_score", 0) >= 0.6]
        if len(reranked_results) < 3:
            reranked_results = [
                r for r in all_reranked if r.get("rerank_score", 0) >= 0.4
            ]
        if len(all_reranked) != len(reranked_results):
            logger.info(
                f"  rerank_score过滤: {len(all_reranked)} → {len(reranked_results)} 条"
            )

        # Step 6.2: 按title做多样性选择，防止单条目占满最终结果
        diverse_results = self._diversify_by_title(reranked_results)

        # Step 6.3: 截断最多5条（后续精简和生成不再重复截断）
        top_results = diverse_results[:5]

        # Step 7: 上下文精简（评估时可跳过以节省1次LLM调用）
        t0 = time.time()
        if skip_compression:
            compressed_results = top_results
            timings["精简"] = 0.0
        else:
            compressed_results = self._compress_context(
                rewrite_result.corrected_query, top_results
            )
            timings["精简"] = time.time() - t0
            logger.info(f"  [精简耗时: {timings['精简']:.2f}s]")

        # 构建搜索结果
        search_results = self._build_search_results(compressed_results)

        # Step 8: 生成回答
        answer = ""
        if generate_answer:
            t0 = time.time()
            answer = self._generate_answer(question, search_results)
            timings["生成"] = time.time() - t0
            logger.info(f"  [生成耗时: {timings['生成']:.2f}s]")

        # Step 9: 语音合成（可选）
        audio_path = None
        if enable_t2v and settings.ENABLE_T2V:
            t0 = time.time()
            audio_path = self._synthesize_speech(answer)
            timings["语音"] = time.time() - t0

        elapsed = time.time() - start_time
        # 打印各节点耗时汇总
        timing_parts = [f"{k}={v:.2f}s" for k, v in timings.items()]
        logger.info(f"查询耗时: {elapsed:.2f}s ({', '.join(timing_parts)})")

        return QueryResult(
            query=question,
            corrected_query=rewrite_result.corrected_query,
            expanded_queries=rewrite_result.expanded_queries,
            hyde_answer=rewrite_result.hyde_answer,
            results=search_results,
            answer=answer,
            audio_path=audio_path,
            metadata={
                "rewrite_mode": rewrite_result.rewrite_mode,
                "corrections": rewrite_result.corrections,
                "elapsed_seconds": elapsed,
            },
        )

    def _multi_query_search(
        self,
        rewrite_result: RewriteResult,
        top_k: int,
        enable_sparse: bool,
    ) -> List[Dict[str, Any]]:
        """多查询检索：批量向量化 + 并行检索"""
        # 构建所有查询文本
        query_texts = [rewrite_result.corrected_query]
        query_texts.extend(rewrite_result.expanded_queries)
        if rewrite_result.hyde_answer:
            query_texts.append(rewrite_result.hyde_answer)

        # 批量向量化（一次调用替代N次）
        t_emb = time.time()
        dense_vectors = self.dense_embedding.embed(query_texts)
        sparse_vectors = self.sparse_embedding.embed(query_texts)
        emb_time = time.time() - t_emb
        logger.info(f"    批量向量化 {len(query_texts)} 条查询: {emb_time:.2f}s")

        # 并行检索
        all_results = []
        seen_doc_ids = set()

        def _search_one(idx, is_primary=False):
            """单条查询检索，扩展/HyDE查询检索量减半以减少噪声"""
            retrieval_count = (
                settings.VECTOR_RETRIEVAL_COUNT
                if is_primary
                else settings.VECTOR_RETRIEVAL_COUNT // 2
            )
            try:
                return self.store.hybrid_search(
                    query_dense=dense_vectors[idx],
                    query_sparse=sparse_vectors[idx],
                    top_k=retrieval_count,
                    dense_weight=settings.VECTOR_WEIGHT,
                    sparse_weight=settings.SPARSE_WEIGHT,
                    enable_sparse=enable_sparse,
                )
            except Exception as e:
                logger.error(f"检索失败: {e}")
                return []

        t_search = time.time()
        for i in range(len(query_texts)):
            is_primary = i == 0  # 原始查询
            results = _search_one(i, is_primary)
            new_count = 0
            for r in results:
                doc_id = r.get("doc_id", "")
                if doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc_id)
                    all_results.append(r)
                    new_count += 1

            label = (
                "原始"
                if i == 0
                else ("扩展" if i <= len(rewrite_result.expanded_queries) else "HyDE")
            )
            logger.info(f"    [{label}] 检索 → {new_count}条新结果")

        search_time = time.time() - t_search
        logger.info(
            f"混合检索合并后: {len(all_results)} 条结果 (检索{search_time:.2f}s)"
        )
        return all_results

    def _filter_results(
        self,
        results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """结果过滤：score阈值过滤

        阈值粗筛，同title多样性由rerank后的_diversify_by_title保证，
        这里不做去重，避免丢失高相关chunk。
        """
        if not results:
            return []

        # 顺序打印结果、序号、标题、分数和内容（去除换行符）
        # for i, r in enumerate(results):
        #     logger.info(
        #         f"  {i + 1}. {r['title']} | {r['score']:.4f} | {r['content'].replace('\n', ' ')[:200]}..."
        #     )

        # 粗筛阈值较低，让更多候选进入reranker做精细筛选
        # 归一化后分数分布长尾，0.1以上都有可能被reranker选中
        threshold = 0.1
        filtered = [r for r in results if r.get("score", 0) >= threshold]

        # 上限30条进入reranker（避免延迟剧增，同时给跨条目关联信息留空间）
        filtered = filtered[:30]

        logger.info(f"结果过滤: {len(results)} -> {len(filtered)} (阈值: {threshold})")
        return filtered

    def _diversify_by_title(
        self,
        results: List[Dict[str, Any]],
        max_per_title: int = 5,
        min_results: int = 3,
    ) -> List[Dict[str, Any]]:
        """rerank后按title做多样性选择

        贪心策略：按rerank_score降序遍历，每个title最多取max_per_title个，
        不足min_results时回退补充。
        """
        if not results:
            return []

        selected = []
        title_count: Dict[str, int] = {}

        for r in results:
            title = r.get("title", "")
            count = title_count.get(title, 0)
            if count < max_per_title:
                selected.append(r)
                title_count[title] = count + 1

        # 兜底：去重后不足min_results，回退补充（放松max_per_title限制）
        if len(selected) < min_results:
            selected_titles = {id(r) for r in selected}
            for r in results:
                if id(r) not in selected_titles:
                    selected.append(r)
                    selected_titles.add(id(r))
                    if len(selected) >= min_results:
                        break

        if len(selected) < len(results):
            logger.info(
                f"  title多样性: {len(results)} -> {len(selected)} (每title最多{max_per_title})"
            )
        return selected

    def _compress_context(
        self,
        query: str,
        results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """上下文精简

        优化：将所有需要精简的内容合并为一次LLM调用。
        """
        if not results:
            return []

        # 取前5条
        top_results = results[:5]

        # 检查哪些需要精简
        needs_compression = []
        compressed = []
        for i, r in enumerate(top_results):
            content = r.get("content", "")
            if not content:
                continue
            if len(content) <= settings.COMPRESSION_MAX_LENGTH:
                compressed.append((i, r))
            else:
                needs_compression.append((i, r))

        # 如果没有需要精简的，直接返回
        if not needs_compression:
            return [r for _, r in compressed]

        # 合并为一次LLM调用
        sections = []
        for idx, (i, r) in enumerate(needs_compression):
            content = r.get("content", "")
            sections.append(f"[文档{idx + 1}]\n{content[:1500]}")

        prompt = f"""请分别精简以下{len(sections)}段内容，保留与用户问题直接相关的信息，移除冗余和无关信息。
保持事实准确性，不添加上下文以外的信息。每段精简后不超过{settings.COMPRESSION_MAX_LENGTH}字符。

用户问题：{query}

{chr(10).join(sections)}

请按如下格式返回（每段用[文档N]标记）：
[文档1]
精简后的内容1
[文档2]
精简后的内容2
..."""

        try:
            response = self.local_llm.generate(
                prompt=prompt,
                system_prompt="你是一个信息精简专家，擅长提取关键信息。",
                temperature=0.1,
                max_tokens=800,
            )

            # 解析精简结果
            parts = re.split(r"\[文档\d+\]", response)
            parts = [p.strip() for p in parts if p.strip()]

            for idx, (i, r) in enumerate(needs_compression):
                r = r.copy()
                if idx < len(parts):
                    r["content"] = parts[idx][: settings.COMPRESSION_MAX_LENGTH]
                else:
                    r["content"] = r.get("content", "")[
                        : settings.COMPRESSION_MAX_LENGTH
                    ]
                compressed.append((i, r))

        except Exception as e:
            logger.warning(f"上下文精简失败: {e}")
            for i, r in needs_compression:
                r = r.copy()
                r["content"] = r.get("content", "")[: settings.COMPRESSION_MAX_LENGTH]
                compressed.append((i, r))

        # 按原始顺序排列
        compressed.sort(key=lambda x: x[0])
        return [r for _, r in compressed]

    def _build_search_results(
        self, results: List[Dict[str, Any]]
    ) -> List[SearchResult]:
        """构建搜索结果列表"""
        search_results = []
        for r in results:
            sr = SearchResult(
                doc_id=r.get("doc_id", ""),
                content=r.get("content", ""),
                title=r.get("title", ""),
                domain=r.get("domain", ""),
                category=r.get("category", ""),
                source_path=r.get("source_path", ""),
                score=r.get("score", 0),
                rerank_score=r.get("rerank_score", 0),
            )
            search_results.append(sr)
        return search_results

    def _generate_answer(
        self,
        question: str,
        results: List[SearchResult],
    ) -> str:
        """生成回答"""
        if not results:
            return "抱歉，我没有找到相关的百科信息来回答您的问题。"

        # 构建上下文
        contexts = []
        for idx, r in enumerate(results[:5], 1):
            source = f"【{r.title}】"
            contexts.append(f"{source}:{r.content}")
            content_one_line = r.content.replace("\n", " ")
            print(
                f"[结果：{idx}] 标题={r.title} | 检索={r.score:.4f} | rerank={r.rerank_score:.4f} | {content_one_line[:50]}"
            )

        context_text = "\n\n---\n\n".join(contexts)

        system_prompt = "你是一个百科知识助手。请根据参考资料准确回答用户的问题，给出具体的事实和数据，完整覆盖参考资料中的关键信息。"

        prompt = f"""用户问题：{question}

参考资料：
{context_text[:6000]}

要求：
1. 回答必须基于参考资料，不要编造内容
2. 完整覆盖参考资料中与问题相关的所有关键信息，尤其是具体的事实、数据、时间、人名、地名等
3. 回答应尽量包含标准答案可能涉及的关键事实，不要遗漏重要细节
4. 保持简洁，不重复已说过的内容
5. 无关的内容忽略掉即可
6. 回答使用纯文本，禁止使用任何Markdown格式符号（如**、##、- 等）"""

        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=settings.LLM_MAX_TOKENS,
        )

        return answer

    def _synthesize_speech(self, text: str) -> Optional[str]:
        """语音合成，返回音频文件路径（复用TTSEngine实例）"""
        if not text:
            return None

        try:
            if self._tts_engine is None:
                from utils import TTSEngine

                self._tts_engine = TTSEngine()
            result = self._tts_engine.synthesize(text)
            if isinstance(result, dict):
                return result.get("audio_path")
            return result
        except Exception as e:
            logger.error(f"语音合成失败: {e}")
            return None
