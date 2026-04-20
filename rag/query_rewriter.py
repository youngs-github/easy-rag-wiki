"""查询改写模块

支持多策略查询改写：
1. 错别字纠错（Typo Correction）
2. 多角度扩展（Multi-angle Expansion）
3. 预测回答（HyDE）
执行顺序：纠错 → 扩展 → HyDE → 向量化检索
"""

import json
import re
from typing import List
from dataclasses import dataclass

from llm import get_local_llm


@dataclass
class RewriteResult:
    """改写结果"""

    original_query: str  # 原始查询
    corrected_query: str  # 纠错后的查询
    corrections: List[dict]  # 纠错详情
    expanded_queries: List[str]  # 扩展查询列表
    hyde_answer: str  # 预测回答
    rewrite_mode: str  # expand / hyde / combined
    explanation: str  # 改写说明


class QueryRewriter:
    """查询改写器"""

    def __init__(self):
        self.llm = get_local_llm()  # 改写用本地Ollama，更快

    def rewrite(
        self,
        query: str,
        mode: str = "auto",
    ) -> RewriteResult:
        """执行查询改写

        优化：纠错+扩展合并为一次LLM调用，HyDE与之并行执行
        """
        # 自动选择改写模式（基于关键词规则，无需LLM路由）
        if mode == "auto":
            mode = self._select_mode(query)

        # Step 1+2: 纠错+扩展合并为一次LLM调用
        # Step 3: HyDE 与纠错+扩展并行执行
        hyde_answer = ""
        need_hyde = mode in ("hyde", "combined")

        if need_hyde:
            # 串行执行：先纠错+扩展，再HyDE
            corrected_query, corrections, expanded_queries = self._correct_and_expand(
                query
            )
            hyde_answer = self._generate_hyde(query)
        else:
            corrected_query, corrections, expanded_queries = self._correct_and_expand(
                query
            )

        return RewriteResult(
            original_query=query,
            corrected_query=corrected_query,
            corrections=corrections,
            expanded_queries=expanded_queries,
            hyde_answer=hyde_answer,
            rewrite_mode=mode,
            explanation=f"纠错{len(corrections)}处, 扩展{len(expanded_queries)}条, HyDE={'是' if hyde_answer else '否'}",
        )

    # 关键词规则（替代 LLM 路由）
    EXPANSION_KEYWORDS = [
        "是什么",
        "多少",
        "定义",
        "什么时候",
        "在哪里",
        "是谁",
        "哪些",
    ]
    COMBINED_KEYWORDS = ["比较", "影响", "介绍", "分析", "探讨", "评价", "对比"]

    def _select_mode(self, query: str) -> str:
        """根据查询关键词选择改写模式（无需LLM路由）"""
        for kw in self.COMBINED_KEYWORDS:
            if kw in query:
                return "combined"  # 探索性查询：扩展+HyDE
        for kw in self.EXPANSION_KEYWORDS:
            if kw in query:
                return "expand"  # 事实查询：仅扩展关键词
        return "hyde"  # 默认：解释性查询，用HyDE提升语义匹配

    def _correct_and_expand(self, query: str) -> tuple:
        """纠错+扩展合并为一次LLM调用

        将原本需要2次LLM调用的纠错和扩展操作合并为1次，减少延迟。
        返回: (corrected_query, corrections, expanded_queries)
        """
        prompt = f"""请对以下查询同时完成两项任务：

任务1-错别字纠错：
- 仅纠正明确的拼写错误（同音字、形近字），不改变用户真实意图
- 模糊情况保留原文，没有错误则返回原始查询

任务2-多角度扩展：
- 生成3条不同角度的改写查询（同义词替换、上下位词扩展、相关概念关联）
- 扩展查询必须与原始查询语义相关，不要偏离主题，每条不超过30字

【原始查询】{query}

请返回JSON格式：
{{
    "corrected_query": "纠错后的查询",
    "corrections": [
        {{"original": "错字", "corrected": "正确字", "type": "同音字/形近字/其他"}}
    ],
    "expanded_queries": [
        "扩展查询1",
        "扩展查询2",
        "扩展查询3"
    ]
}}"""

        system_prompt = (
            "你是一个中文查询优化专家。仅返回JSON格式结果，不要包含其他内容。"
        )

        try:
            response = self.llm.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=0.3,
                max_tokens=800,
            )
            result = self._parse_json_response(response)

            # 解析纠错结果
            corrected = result.get("corrected_query", query)
            corrections = result.get("corrections", [])
            if not corrected or not isinstance(corrected, str):
                corrected = query
            if not isinstance(corrections, list):
                corrections = []

            # 解析扩展结果
            expanded = result.get("expanded_queries", [])
            if not isinstance(expanded, list):
                expanded = []
            if not expanded:
                expanded = [query]
            expanded = expanded[:3]

            return corrected, corrections, expanded

        except Exception as e:
            print(f"纠错+扩展失败: {e}")
            return query, [], [query]

    def _generate_hyde(self, query: str) -> str:
        """预测回答（HyDE）

        使用LLM对查询内容进行预测回答，
        将预测回答向量化后用于检索。
        """
        prompt = f"""请对以下问题给出一个详细的预测回答。你的回答将被用于信息检索的语义匹配。

【问题】{query}

请给出一个200字以内的预测回答，包含可能的答案框架和关键信息。"""

        system_prompt = "你是一个知识百科助手，擅长给出简洁准确的预测性回答。"

        try:
            response = self.llm.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=0.7,
                max_tokens=500,
            )
            return response.strip()

        except Exception as e:
            print(f"HyDE生成失败: {e}")
            return ""

    def _parse_json_response(self, response: str) -> dict:
        """解析LLM的JSON响应"""
        # 尝试直接解析
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # 尝试提取JSON块
        json_match = re.search(r"\{[^{}]*\}", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # 尝试提取更复杂的嵌套JSON
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        return {}
