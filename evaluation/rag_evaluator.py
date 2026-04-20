"""RAG评估模块

支持生成质量和检索质量两大类评估指标。
"""

import json
import re
import time
import math
import logging
from typing import List, Dict
from dataclasses import dataclass, field

from rag import RAGEngine
from llm import get_llm, get_local_llm
from config.settings import settings
from utils.normalize import trad_to_simp

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """评估样本"""

    question: str
    ground_truth: str
    expected_titles: List[str] = field(default_factory=list)
    domain: str = ""
    source_doc_id: str = ""


@dataclass
class EvalResult:
    """评估结果"""

    question: str
    answer: str
    contexts: List[str]
    ground_truth: str
    retrieved_titles: List[str] = field(default_factory=list)

    # 生成质量指标
    faithfulness: float = 0.0
    relevance: float = 0.0
    completeness: float = 0.0
    conciseness: float = 0.0

    # 检索质量指标
    context_recall: float = 0.0
    hit_rate: float = 0.0
    retrieval_accuracy: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0

    # 额外信息
    latency_ms: float = 0.0
    domain: str = ""


class RAGEvaluator:
    """RAG系统评估器"""

    def __init__(self, rag_engine: RAGEngine = None):
        self.engine = rag_engine or RAGEngine()
        self.engine.initialize()
        # 评估打分LLM：跟随USE_REMOTE_LLM配置，异常时回退到本地LLM
        self._eval_llm = get_llm() if settings.USE_REMOTE_LLM else get_local_llm()
        self._fallback_llm = get_local_llm() if settings.USE_REMOTE_LLM else None

    # ==================== LLM评估指标 ====================

    @staticmethod
    def _parse_llm_score_json(result: str, required_keys: dict) -> dict:
        """从LLM返回中提取JSON评分，解析失败返回None

        Args:
            result: LLM返回的原始文本
            required_keys: 字典，key为期望的字段名，value为默认值
        Returns:
            解析成功的dict，或None
        """
        if not result:
            return None
        # 先尝试直接找花括号内容（最快路径）
        json_match = re.search(r"\{[^{}]*\}", result)
        if not json_match:
            # 清理后再提取
            cleaned = re.sub(r"<[^>]+>.*?</[^>]+>", "", result, flags=re.DOTALL)
            cleaned = re.sub(r"```json\s*", "", cleaned)
            cleaned = re.sub(r"```", "", cleaned)
            cleaned = re.sub(r"^[^{]*", "", cleaned)
            json_match = re.search(r"\{[^{}]*\}", cleaned)

        if json_match:
            try:
                scores = json.loads(json_match.group())
                if all(k in scores for k in required_keys):
                    parsed = {}
                    for key, default in required_keys.items():
                        try:
                            parsed[key] = min(1.0, max(0.0, float(scores[key])))
                        except (ValueError, TypeError):
                            parsed[key] = default
                    return parsed
            except json.JSONDecodeError:
                pass
        return None

    def _calculate_llm_metrics(
        self, question: str, answer: str, contexts: List[str], ground_truth: str
    ) -> Dict[str, float]:
        """合并计算所有LLM评估指标（1次LLM调用）

        合并 faithfulness、relevance、completeness、conciseness 为一次调用。
        """
        defaults = {
            "faithfulness": 0.5,
            "relevance": 0.5,
            "completeness": 0.5,
            "conciseness": 0.5,
        }

        if not answer or not question:
            return defaults

        llm = self._eval_llm
        check_count = min(len(contexts), 5) if contexts else 0

        context_list_text = ""
        for i, ctx in enumerate(contexts[:check_count]):
            context_list_text += f"\n  文档{i + 1}: {ctx[:300]}"
        if not context_list_text:
            context_list_text = "\n  无检索文档"

        prompt = f"""请评估以下RAG系统的回答质量和检索质量，给出0到1之间的分数。

问题：{question}
标准答案：{ground_truth[:500]}
检索到的文档：{context_list_text}
实际回答：{answer[:1000]}

评估维度和评分标准：
1. faithfulness（忠实度）：回答中的信息是否全部来自检索文档，未引入外部信息。
   - 0.8-1.0：所有信息均来自检索文档，无编造
   - 0.5-0.7：大部分信息来自检索文档，少量推断但不矛盾
   - 0.0-0.4：包含检索文档中没有的信息或与文档矛盾
2. relevance（相关性）：回答是否针对用户问题的核心内容。
   - 0.8-1.0：直接回答了问题核心
   - 0.5-0.7：部分回答了问题，但有偏题内容
   - 0.0-0.4：基本没有回答问题
3. completeness（完整性）：回答是否覆盖了标准答案中的关键信息。
   - 0.8-1.0：覆盖了标准答案的主要观点
   - 0.5-0.7：覆盖了部分关键信息，有遗漏
   - 0.0-0.4：遗漏了大部分关键信息
4. conciseness（简洁性）：回答是否简洁无冗余。
   - 0.8-1.0：简洁精炼，无重复或无关内容
   - 0.5-0.7：有少量冗余但不严重
   - 0.0-0.4：大量重复或无关内容

请返回JSON格式：
{{"faithfulness": 0.8, "relevance": 0.9, "completeness": 0.7, "conciseness": 0.8}}"""

        system_prompt = (
            "你是一个专业的RAG系统评估专家，请客观公正地评分。仅返回JSON格式结果。"
        )

        # 第一优先级：主LLM（重试3次）
        try:
            parsed = None
            for attempt in range(3):
                result = llm.generate(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=0.1,
                    max_tokens=500,
                )
                if not result:
                    logger.warning(f"评估LLM返回空结果(第{attempt + 1}次)")
                    continue

                parsed = self._parse_llm_score_json(result, defaults)
                if parsed is not None:
                    return parsed

                logger.warning(
                    f"无法从评估LLM返回中提取JSON(第{attempt + 1}次): {result.replace('\n', ' ')[:200]}"
                )

        except Exception as e:
            logger.error(f"主LLM评估异常: {e}")

        # 第二优先级：本地LLM兜底（仅当主LLM为远程时）
        if self._fallback_llm:
            try:
                logger.info("主LLM失败，回退到本地LLM评估")
                for attempt in range(2):
                    result = self._fallback_llm.generate(
                        prompt,
                        system_prompt=system_prompt,
                        temperature=0.1,
                        max_tokens=500,
                    )
                    if not result:
                        continue
                    parsed = self._parse_llm_score_json(result, defaults)
                    if parsed is not None:
                        return parsed
            except Exception as e:
                logger.error(f"本地LLM兜底评估也失败: {e}")

        # 第三优先级：返回默认值
        logger.warning("所有LLM评估均失败，使用默认值")
        return defaults

    # ==================== 检索质量指标 ====================

    def _calculate_context_recall(
        self, ground_truth: str, contexts: List[str]
    ) -> float:
        """上下文召回率：标准答案中的信息是否被检索到

        基于ngram重叠度近似计算，包含2/3/4-gram。
        注意：这是词法层面的近似，无法捕捉语义等价但措辞不同的表达
        （如“秦始皇统一六国”与“秦王政灭六国完成统一”ngram重叠低但语义等价）。
        """
        if not ground_truth or not contexts:
            return 0.0

        def normalize_chinese(text):
            """繁简统一 + 去标点"""
            text = trad_to_simp(text)
            # 去标点
            text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", text)
            return text

        def extract_ngrams(text, n=2):
            words = set()
            chinese = re.findall(r"[\u4e00-\u9fa5]+", text)
            for phrase in chinese:
                normalized = normalize_chinese(phrase)
                for i in range(len(normalized) - n + 1):
                    words.add(normalized[i : i + n])
                if len(normalized) <= 4:
                    words.add(normalized)
            return words

        gt_words = set()
        for n in [2, 3, 4]:
            gt_words.update(extract_ngrams(ground_truth, n))

        if not gt_words:
            return 0.0

        ctx_text = " ".join(contexts)
        ctx_words = set()
        for n in [2, 3, 4]:
            ctx_words.update(extract_ngrams(ctx_text, n))

        overlap = len(gt_words & ctx_words)
        return overlap / len(gt_words)

    @staticmethod
    def _normalize_title(title: str) -> str:
        """归一化标题：繁简统一+去空格+小写"""
        t = title.lower().strip()
        # 繁简统一（使用 opencc 全量转换）
        t = trad_to_simp(t)
        return t

    @staticmethod
    def _is_title_match(ret_title: str, exp_title: str) -> bool:
        """判断两个标题是否匹配

        支持子串匹配和核心词匹配：
        - 完全匹配
        - 子串包含匹配
        - 括号内容匹配（如"物理学 (亚里士多德)" 匹配 "物理学"）
        """
        ret = RAGEvaluator._normalize_title(ret_title)
        exp = RAGEvaluator._normalize_title(exp_title)
        if not ret or not exp:
            return False
        # 完全匹配
        if ret == exp:
            return True
        # 子串包含
        if exp in ret or ret in exp:
            return True
        # 去掉括号后匹配（处理消歧义标题）
        ret_base = re.sub(r"[\(（].*?[\)）]", "", ret).strip()
        exp_base = re.sub(r"[\(（].*?[\)）]", "", exp).strip()
        if (
            ret_base
            and exp_base
            and (ret_base == exp_base or ret_base in exp_base or exp_base in ret_base)
        ):
            return True
        return False

    def _calculate_mrr(
        self, retrieved_titles: List[str], expected_titles: List[str]
    ) -> float:
        """平均倒数排名：第一个正确结果的排名倒数的均值

        MRR = 1/rank(第一个匹配结果的排名位置)
        """
        if not expected_titles:
            return 0.0  # 无期望标题时无法判断检索正确性，返回0而非满分
        if not retrieved_titles:
            return 0.0

        for rank, title in enumerate(retrieved_titles, start=1):
            for expected in expected_titles:
                if self._is_title_match(title, expected):
                    return 1.0 / rank

        return 0.0

    def _calculate_hit_rate(
        self, retrieved_titles: List[str], expected_titles: List[str]
    ) -> float:
        """命中率：期望文档是否出现在检索结果中"""
        if not expected_titles:
            return 0.0  # 无期望标题时无法判断检索正确性，返回0而非满分
        if not retrieved_titles:
            return 0.0

        hits = 0
        for exp in expected_titles:
            for ret in retrieved_titles:
                if self._is_title_match(ret, exp):
                    hits += 1
                    break

        return hits / len(expected_titles)

    def _calculate_retrieval_accuracy(
        self, contexts: List[str], ground_truth: str
    ) -> float:
        """检索准确率：基于内容重叠判断每个 chunk 是否包含答案相关信息

        从 ground_truth 提取关键 n-gram 片段，检查每个 chunk 是否包含这些片段。
        比 title 匹配更精确：跨文档的有效 chunk 也能被正确识别为"命中"。

        precision = 命中chunk数 / 总chunk数
        recall = 被覆盖的关键片段数 / 总关键片段数
        F3 = (1+β²) * P * R / (β² * P + R)，β=3 侧重 recall
        """
        if not contexts:
            return 0.0
        if not ground_truth or not ground_truth.strip():
            return 1.0

        gt = trad_to_simp(ground_truth)

        # 从 ground_truth 提取关键 n-gram（连续4字以上的中文片段 + 数字/年份）
        # 这些是答案中的"事实锚点"
        key_fragments = set()
        # 提取中文连续片段（>=4字），按4-gram滑窗
        cn_text = re.findall(r"[\u4e00-\u9fa5]{4,}", gt)
        for seg in cn_text:
            # 滑窗提取4-gram
            for i in range(len(seg) - 3):
                key_fragments.add(seg[i : i + 4])
        # 提取数字/年份/专有名词片段
        numbers = re.findall(r"\d[\d.,%-]+\d|\d{4}年", gt)
        key_fragments.update(numbers)

        if not key_fragments:
            # ground_truth 太短或无有效片段，降级为简单包含检查
            for ctx in contexts:
                if gt.strip() in trad_to_simp(ctx):
                    return 1.0
            return 0.0

        # 计算每个 chunk 是否"命中"（包含至少1个关键片段）
        chunk_hits = 0
        covered_fragments = set()
        for ctx in contexts:
            ctx_norm = trad_to_simp(ctx)
            hit = False
            for frag in key_fragments:
                if frag in ctx_norm:
                    covered_fragments.add(frag)
                    hit = True
            if hit:
                chunk_hits += 1

        precision = chunk_hits / len(contexts)
        recall = len(covered_fragments) / len(key_fragments)

        if precision + recall == 0:
            return 0.0

        # F3（β=3）：侧重 recall，RAG 场景中找到答案内容比结果纯度更重要
        beta_sq = 9.0
        f3 = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)
        return min(1.0, f3)

    def _calculate_ndcg(
        self, retrieved_titles: List[str], expected_titles: List[str]
    ) -> float:
        """归一化折损累计增益（支持分级相关性）

        NDCG = DCG / IDCG，值域 [0, 1]。
        增益分级：
        - 完全匹配：gain = 1.0
        - 部分匹配（子串包含/括号消歧义匹配）：gain = 0.5
        - 不匹配：gain = 0.0
        每个expected最多匹配一次，防止NDCG>1。
        """
        if not expected_titles or not retrieved_titles:
            return 0.0

        def _match_gain(ret, exp):
            """计算匹配增益：完全匹配=1.0，部分匹配=0.5，不匹配=0.0"""
            ret_norm = self._normalize_title(ret)
            exp_norm = self._normalize_title(exp)
            if not ret_norm or not exp_norm:
                return 0.0
            # 完全匹配
            if ret_norm == exp_norm:
                return 1.0
            # 部分匹配：子串包含
            if exp_norm in ret_norm or ret_norm in exp_norm:
                return 0.5
            # 部分匹配：括号消歧义
            ret_base = re.sub(r"[\(（].*?[\)）]", "", ret_norm).strip()
            exp_base = re.sub(r"[\(（].*?[\)）]", "", exp_norm).strip()
            if (
                ret_base
                and exp_base
                and (
                    ret_base == exp_base or ret_base in exp_base or exp_base in ret_base
                )
            ):
                return 0.5
            return 0.0

        # 计算DCG（每个expected只匹配一次，取最高gain）
        matched_expected = set()  # 已匹配的expected索引
        dcg = 0.0
        for i, ret in enumerate(retrieved_titles):
            best_gain = 0.0
            best_j = -1
            for j, exp in enumerate(expected_titles):
                if j not in matched_expected:
                    gain = _match_gain(ret, exp)
                    if gain > best_gain:
                        best_gain = gain
                        best_j = j
            if best_gain > 0 and best_j >= 0:
                dcg += best_gain / math.log2(i + 2)
                matched_expected.add(best_j)

        # 计算IDCG（理想排序：所有expected按gain=1.0排在最前）
        idcg = sum(
            1.0 / math.log2(i + 2)
            for i in range(min(len(expected_titles), len(retrieved_titles)))
        )

        return min(1.0, dcg / idcg) if idcg > 0 else 0.0

    @staticmethod
    def _strip_citations(answer: str) -> str:
        """剥离回答末尾的引用来源标注，避免评估时被当作噪音

        常见格式：
        - 引用来源：xxx、yyy
        - 引用：xxx
        - 来源：xxx、yyy
        - 参考：xxx
        """
        if not answer:
            return answer
        # 匹配末尾的引用来源行（整行或段落结尾）
        cleaned = re.sub(
            r"[\n。]*\s*(?:引用来源|引用|来源|参考来源|参考)[:：]\s*.+$",
            "",
            answer,
            flags=re.DOTALL,
        )
        return cleaned.strip()

    # ==================== 评估流程 ====================

    def evaluate_sample(
        self, sample: EvalSample, skip_compression: bool = True
    ) -> EvalResult:
        """评估单个样本

        Args:
            sample: 评估样本
            skip_compression: 是否跳过上下文压缩，默认True（评估场景通常不需要压缩）
        """
        start_time = time.time()

        query_result = self.engine.query(
            question=sample.question,
            top_k=5,
            generate_answer=True,
            skip_compression=skip_compression,
        )

        latency = (time.time() - start_time) * 1000

        contexts = [r.content for r in query_result.results]
        # 保持结果原始顺序的去重标题列表（用于 MRR / NDCG / hit_rate）
        seen_titles = set()
        retrieved_titles = []
        for r in query_result.results:
            if r.title and r.title not in seen_titles:
                seen_titles.add(r.title)
                retrieved_titles.append(r.title)

        # 剥离引用来源后再评估，避免引用标注被当作噪音
        answer_for_eval = self._strip_citations(query_result.answer)

        result = EvalResult(
            question=sample.question,
            answer=query_result.answer,
            contexts=contexts,
            ground_truth=sample.ground_truth,
            retrieved_titles=retrieved_titles,
            latency_ms=latency,
            domain=sample.domain,
        )

        # LLM评估指标（合并为一次LLM调用，用剥离引用后的answer评估）
        llm_metrics = self._calculate_llm_metrics(
            sample.question, answer_for_eval, contexts, sample.ground_truth
        )
        result.faithfulness = llm_metrics["faithfulness"]
        result.relevance = llm_metrics["relevance"]
        result.completeness = llm_metrics["completeness"]
        result.conciseness = llm_metrics["conciseness"]

        # 检索质量指标（算法计算）
        result.context_recall = self._calculate_context_recall(
            sample.ground_truth, contexts
        )
        result.mrr = self._calculate_mrr(retrieved_titles, sample.expected_titles)
        result.hit_rate = self._calculate_hit_rate(
            retrieved_titles, sample.expected_titles
        )
        result.retrieval_accuracy = self._calculate_retrieval_accuracy(
            contexts, sample.ground_truth
        )
        result.ndcg = self._calculate_ndcg(retrieved_titles, sample.expected_titles)

        return result

    def evaluate_dataset(self, samples: List[EvalSample]) -> tuple:
        """评估整个数据集

        串行执行：pymilvus的gRPC连接不支持多线程fork，
        ThreadPoolExecutor会导致gRPC fork警告和死锁，
        串行反而更快更稳定。
        """
        results = [None] * len(samples)

        for i, sample in enumerate(samples):
            print(f"[开始] 评估样本 {i + 1}/{len(samples)}: {sample.question[:30]}...")
            result = self.evaluate_sample(sample)
            print(
                f"[完成] 样本 {i + 1}: F={result.faithfulness:.2f} R={result.relevance:.2f} C={result.completeness:.2f} HR={result.hit_rate:.2f} latency={result.latency_ms:.0f}ms"
            )
            results[i] = result

        # 过滤 None（理论上不应该有）
        results = [r for r in results if r is not None]

        # 计算平均指标
        metrics = {
            "total_samples": len(results),
            # 生成质量
            "avg_faithfulness": sum(r.faithfulness for r in results) / len(results),
            "avg_relevance": sum(r.relevance for r in results) / len(results),
            "avg_completeness": sum(r.completeness for r in results) / len(results),
            "avg_conciseness": sum(r.conciseness for r in results) / len(results),
            # 检索质量
            "avg_context_recall": sum(r.context_recall for r in results) / len(results),
            "avg_hit_rate": sum(r.hit_rate for r in results) / len(results),
            "avg_retrieval_accuracy": sum(r.retrieval_accuracy for r in results)
            / len(results),
            "avg_mrr": sum(r.mrr for r in results) / len(results),
            "avg_ndcg": sum(r.ndcg for r in results) / len(results),
            # 性能
            "avg_latency_ms": sum(r.latency_ms for r in results) / len(results),
        }

        # 按领域分组统计
        domain_metrics = {}
        for r in results:
            domain = r.domain or "未知"
            if domain not in domain_metrics:
                domain_metrics[domain] = []
            domain_metrics[domain].append(r)

        for domain, domain_results in domain_metrics.items():
            metrics[f"{domain}_count"] = len(domain_results)
            metrics[f"{domain}_overall"] = sum(
                (r.faithfulness + r.relevance + r.context_recall) / 3
                for r in domain_results
            ) / len(domain_results)

        return metrics, results

    def print_result(self, result: EvalResult):
        """打印单个评估结果"""
        print(f"\n{'=' * 70}")
        print(f"问题: {result.question}")
        print(f"领域: {result.domain}")

        print("\n【生成质量】")
        print(f"  忠实度 (Faithfulness):   {result.faithfulness:.2f}")
        print(f"  相关性 (Relevance):      {result.relevance:.2f}")
        print(f"  完整性 (Completeness):   {result.completeness:.2f}")
        print(f"  简洁性 (Conciseness):    {result.conciseness:.2f}")

        print("\n【检索质量】")
        print(f"  上下文召回率 (Recall):    {result.context_recall:.2f}")
        print(f"  命中率 (Hit Rate):        {result.hit_rate:.2f}")
        print(f"  检索准确率 (Accuracy):    {result.retrieval_accuracy:.2f}")
        print(f"  MRR:                      {result.mrr:.2f}")
        print(f"  NDCG:                     {result.ndcg:.2f}")

        print(f"\n  延迟: {result.latency_ms:.0f}ms")
        print(f"{'=' * 70}")

    def print_metrics(self, metrics: Dict[str, float]):
        """打印汇总指标"""
        print(f"\n{'=' * 70}")
        print("              中文百科RAG系统评估报告")
        print(f"{'=' * 70}")
        print(f"样本数量: {metrics['total_samples']}")

        print("\n【生成质量指标】")
        print(f"  忠实度 (Faithfulness):   {metrics['avg_faithfulness']:.2f}")
        print(f"  相关性 (Relevance):      {metrics['avg_relevance']:.2f}")
        print(f"  完整性 (Completeness):   {metrics['avg_completeness']:.2f}")
        print(f"  简洁性 (Conciseness):    {metrics['avg_conciseness']:.2f}")

        print("\n【检索质量指标】")
        print(f"  上下文召回率 (Recall):    {metrics['avg_context_recall']:.2f}")
        print(f"  命中率 (Hit Rate):        {metrics['avg_hit_rate']:.2f}")
        print(f"  检索准确率 (Accuracy):    {metrics['avg_retrieval_accuracy']:.2f}")
        print(f"  MRR:                      {metrics['avg_mrr']:.2f}")
        print(f"  NDCG:                     {metrics['avg_ndcg']:.2f}")

        print("\n【性能】")
        print(f"  平均延迟: {metrics['avg_latency_ms']:.0f}ms")

        # 按领域打印
        domains = [
            k.replace("_count", "") for k in metrics.keys() if k.endswith("_count")
        ]
        if domains:
            print("\n【领域得分】")
            for domain in domains:
                if f"{domain}_overall" in metrics:
                    print(
                        f"  {domain}: {metrics[f'{domain}_overall']:.2f} ({metrics[f'{domain}_count']}个样本)"
                    )

        print(f"{'=' * 70}")
