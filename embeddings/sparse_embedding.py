"""稀疏向量嵌入模块

使用BM25/SPLADE风格的稀疏向量化，基于关键词提取和哈希映射。
"""

import re
from typing import List, Dict

from config.settings import settings
from utils.normalize import trad_to_simp


class SparseEmbedding:
    """稀疏向量嵌入（BM25/SPLADE风格）"""

    def __init__(self):
        self.stop_words = set(
            [
                "的",
                "了",
                "和",
                "是",
                "在",
                "有",
                "我",
                "不",
                "这",
                "个",
                "们",
                "中",
                "来",
                "上",
                "大",
                "为",
                "着",
                "说",
                "他",
                "她",
                "它",
                "你",
                "您",
                "就",
                "也",
                "很",
                "要",
                "会",
                "能",
                "把",
                "到",
                "去",
                "让",
                "与",
                "等",
                "或",
                "但",
                "如",
                "而",
                "及",
                "对",
                "被",
                "从",
                "以",
                "自",
                "向",
                "比",
                "更",
                "最",
                "都",
                "什么",
                "怎么",
                "如何",
                "为什么",
                "哪",
                "哪些",
                "几个",
                "多少",
                "可以",
                "可能",
                "应该",
                "需要",
                "请",
                "帮",
                "想",
                "要",
                "一",
                "二",
                "三",
                "四",
                "五",
                "六",
                "七",
                "八",
                "九",
                "十",
                "之",
                "其",
                "则",
                "所",
                "该",
                "此",
                "每",
                "各",
                "本",
                "当",
            ]
        )

    def _tokenize(self, text: str) -> List[str]:
        """分词：提取中文词组和英文单词

        分词前先繁→简统一，确保繁简不同写法的同一个词
        生成相同的 n-gram，映射到稀疏向量的同一槽位。
        """
        # 繁→简统一
        text = trad_to_simp(text)

        # 提取中文（2字以上）和英文单词
        tokens = []
        # 中文：2-4字的词组
        chinese_chars = re.findall(r"[\u4e00-\u9fa5]+", text)
        for phrase in chinese_chars:
            # 生成2-4字的n-gram
            for n in [2, 3, 4]:
                for i in range(len(phrase) - n + 1):
                    tokens.append(phrase[i : i + n])
            # 保留完整词组（4字以内）
            if len(phrase) <= 4:
                tokens.append(phrase)

        # 英文单词
        english_words = re.findall(r"[a-zA-Z]{2,}", text.lower())
        tokens.extend(english_words)

        return tokens

    def _extract_keywords(self, text: str) -> Dict[str, float]:
        """提取关键词及其权重"""
        tokens = self._tokenize(text)

        # 过滤停用词
        keywords = {}
        for token in tokens:
            if token in self.stop_words:
                continue
            if len(token) < 2:
                continue
            keywords[token] = keywords.get(token, 0) + 1.0

        # 对长词给予更高权重（更具体的词汇通常更有区分度）
        for token in keywords:
            if len(token) >= 4:
                keywords[token] *= 1.5

        return keywords

    def embed(self, texts: List[str]) -> List[Dict[int, float]]:
        """批量生成稀疏向量（字典格式）"""
        sparse_vectors = []
        for text in texts:
            keywords = self._extract_keywords(text)
            sparse_vec = {}
            for word, weight in keywords.items():
                idx = abs(hash(word)) % settings.SPARSE_DIM
                sparse_vec[idx] = sparse_vec.get(idx, 0) + weight
            sparse_vectors.append(sparse_vec)
        return sparse_vectors

    def embed_single(self, text: str) -> Dict[int, float]:
        """生成单个文本的稀疏向量"""
        return self.embed([text])[0]
