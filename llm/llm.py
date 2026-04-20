"""LLM模块

使用OpenAI兼容接口（MiniMax）封装LLM调用。
base_url设为 https://api.minimaxi.com/v1，OpenAI SDK自动拼接 /chat/completions。
"""

import re
import logging
import time
from typing import Optional, List, Dict
from openai import OpenAI

from config.settings import settings

logger = logging.getLogger(__name__)


def _strip_thinking(text: str) -> str:
    """清除LLM返回的思考链（如 <think>...</think> 或 OUGH... 等推理过程）"""
    if not text:
        return text
    # MiniMax-M2.7 返回 <think>...</think> 思考链
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # 清理开头的空白
    cleaned = cleaned.strip()
    # 如果清理后为空，返回原文
    return cleaned if cleaned else text.strip()


class LLM:
    """OpenAI兼容LLM封装（支持远程MiniMax和本地Ollama）"""

    # 重试配置
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # 首次重试等待秒数，后续指数退避

    def __init__(self, api_url: str = None, api_key: str = None, model: str = None):
        self.client = OpenAI(
            api_key=api_key or settings.OPENAI_KEY,
            base_url=api_url or settings.OPENAI_URL,
        )
        self.model = model or settings.OPENAI_MODEL

    def _call_with_retry(self, api_func, label: str = "LLM"):
        """带重试的API调用，指数退避"""
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                return api_func()
            except Exception as e:
                if attempt < self.MAX_RETRIES:
                    delay = self.RETRY_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        f"{label}调用失败(第{attempt}次): {e}，{delay}s后重试..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"{label}调用失败(第{attempt}次，已达最大重试): {e}")
        return ""

    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """生成文本（带重试）"""
        temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
        max_tokens = settings.LLM_MAX_TOKENS if max_tokens is None else max_tokens

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        def _call():
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=settings.LLM_TIMEOUT,
            )
            content = response.choices[0].message.content or ""
            return _strip_thinking(content)

        return self._call_with_retry(_call, "LLM生成")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """对话生成（带重试）"""
        temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
        max_tokens = settings.LLM_MAX_TOKENS if max_tokens is None else max_tokens

        def _call():
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=settings.LLM_TIMEOUT,
            )
            content = response.choices[0].message.content or ""
            return _strip_thinking(content)

        return self._call_with_retry(_call, "LLM对话")


# 全局LLM实例
_llm_instance: Optional[LLM] = None
_local_llm_instance: Optional[LLM] = None


def get_llm() -> LLM:
    """获取远程LLM实例（MiniMax，用于回答生成）"""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLM(
            api_url=settings.OPENAI_URL,
            api_key=settings.OPENAI_KEY,
            model=settings.OPENAI_MODEL,
        )
    return _llm_instance


def get_local_llm() -> LLM:
    """获取本地LLM实例（Ollama，用于路由/改写等轻量任务）"""
    global _local_llm_instance
    if _local_llm_instance is None:
        _local_llm_instance = LLM(
            api_url=settings.LOCAL_LLM_URL,
            api_key="ollama",  # Ollama不需要key，随便填
            model=settings.LOCAL_LLM_MODEL,
        )
    return _local_llm_instance
