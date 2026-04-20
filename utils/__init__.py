"""工具模块（文本归一化 + 语音合成）"""

from .normalize import trad_to_simp
from .tts_engine import TTSEngine

__all__ = ["trad_to_simp", "TTSEngine"]
