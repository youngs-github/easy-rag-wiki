"""密集向量嵌入模块

使用Ollama API调用bge-m3生成1024维密集向量。
"""

import numpy as np
from typing import List
import requests
import logging
import time

from config.settings import settings
from utils.normalize import trad_to_simp

logger = logging.getLogger(__name__)


class DenseEmbedding:
    """密集向量嵌入（使用Ollama）"""

    def __init__(self, model: str = None):
        self.model = model or settings.EMBEDDING_MODEL
        self.base_url = settings.OLLAMA_BASE_URL
        self.dim = settings.EMBEDDING_DIM
        self.max_text_length = settings.EMBEDDING_MAX_TEXT_LENGTH
        self.embed_batch_size = settings.EMBEDDING_BATCH_SIZE
        self.fallback_text_length = settings.EMBEDDING_FALLBACK_TEXT_LENGTH

    def embed(self, texts: List[str], max_retries: int = 3) -> np.ndarray:
        """批量生成密集向量

        优先使用Ollama的批量embedding接口(/api/embed)，
        不支持时回退到逐条调用(/api/embeddings)。
        内部自动按EMBED_BATCH_SIZE分批，防止单次请求token总量超限。
        每次调用带重试（指数退避），避免Ollama瞬时过载导致500。
        """
        if not texts:
            return np.array([])

        # 繁→简统一 + 截断过长文本
        processed = []
        for text in texts:
            text = trad_to_simp(text)
            if len(text) > self.max_text_length:
                text = text[: self.max_text_length]
            processed.append(text)

        # 按EMBED_BATCH_SIZE分批调用，拼接结果
        all_embeddings = []
        for i in range(0, len(processed), self.embed_batch_size):
            batch = processed[i : i + self.embed_batch_size]
            batch_embs = self._embed_batch(batch, max_retries)
            all_embeddings.extend(batch_embs)

        return np.array(all_embeddings, dtype=np.float32)

    def _embed_batch(self, texts: List[str], max_retries: int = 3) -> list:
        """单批次调用Ollama embed接口，失败回退到逐条模式"""
        # 尝试批量接口（带重试）
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": texts},
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
                embeddings = data.get("embeddings", [])
                if len(embeddings) == len(texts):
                    return embeddings
                # 长度不匹配，重试
                logger.warning(
                    f"批量embed返回{len(embeddings)}条，期望{len(texts)}条，重试"
                )
            except Exception as e:
                if attempt < max_retries:
                    delay = 2**attempt
                    logger.warning(f"批量embed失败(第{attempt}次): {e}，{delay}s后重试")
                    time.sleep(delay)
                else:
                    logger.warning(f"批量embed失败(第{attempt}次)，回退到逐条模式")

        # 回退：逐条调用（带重试）
        return [self._embed_single_with_retry(text, max_retries) for text in texts]

    def _embed_single_with_retry(self, text: str, max_retries: int = 3) -> list:
        """逐条调用embedding接口，带指数退避重试 + context_length失败时自动截断重试"""
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    timeout=60,
                )
                response.raise_for_status()
                return response.json().get("embedding", [])
            except Exception as e:
                err_msg = str(e)
                is_context_length_error = "context length" in err_msg or (
                    hasattr(e, "response")
                    and e.response is not None
                    and "context length" in e.response.text
                )
                # 如果是context_length超限且文本还能截短，立即截断重试
                if is_context_length_error and len(text) > self.fallback_text_length:
                    logger.warning(
                        f"context_length超限，文本从{len(text)}字截断到{self.fallback_text_length}字重试"
                    )
                    text = text[: self.fallback_text_length]
                    continue
                if attempt < max_retries:
                    delay = 2**attempt
                    logger.warning(f"逐条embed失败(第{attempt}次): {e}，{delay}s后重试")
                    time.sleep(delay)
                else:
                    logger.error(
                        f"逐条embed彻底失败(已重试{max_retries}次): {e} | "
                        f"文本前50字: {text[:50]}... → 返回零向量，该条数据检索将不可达"
                    )
                    return [0.0] * self.dim

    def embed_single(self, text: str) -> np.ndarray:
        """生成单个文本的密集向量"""
        return self.embed([text])[0]
