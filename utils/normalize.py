"""中文文本归一化工具

提供繁→简转换，确保入库和查询时中文文本使用统一的简体编码。
"""

from opencc import OpenCC

# 全局单例，t2s.json 是 opencc 内置的繁体→简体配置
_converter = OpenCC("t2s")


def trad_to_simp(text: str) -> str:
    """繁体→简体转换

    覆盖 2000+ 常用繁简对应（远超手工映射表的 ~80 字）。
    如果输入本身就是简体，则原样返回，无副作用。
    """
    if not text:
        return text
    return _converter.convert(text)
