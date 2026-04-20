"""百科文本分块处理器

流程：Wiki标记深度清理 → 按章节标题分割 → 短章节合并 → 长章节按段落再分 → 上下文前缀
"""

import re
import hashlib
import logging
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass, field

from config.settings import settings
from utils.normalize import trad_to_simp
from .wiki_loader import WikiDocument

logger = logging.getLogger(__name__)


@dataclass
class WikiChunk:
    """百科分块"""

    doc_id: str  # 分块唯一ID
    content: str  # 分块内容
    title: str  # 所属文档标题
    doc_type: str  # 文档类型
    source_path: str  # 源文件路径
    category: str  # 内容分类
    domain: str  # 所属领域
    source_file: str  # 源文件名
    doc_timestamp: int  # 文档最后编辑时间
    chunk_index: int  # 分块序号
    parent_doc_id: str = ""  # 父文档ID
    metadata: Dict[str, Any] = field(default_factory=dict)


class WikiMarkupCleaner:
    """Wiki标记深度清理器

    将残留的Wiki标记语言清理为可读的纯文本，
    包括模板引用、引用标签、链接、格式标记等。
    """

    @staticmethod
    def clean(text: str) -> str:
        """深度清理Wiki标记"""
        # 1. 移除 <!-- HTML注释 -->
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

        # 2. HTML实体解码（必须在ref清理之前，因为源文本中可能有 &lt;ref&gt; 编码）
        text = re.sub(r"&lt;", "<", text)
        text = re.sub(r"&gt;", ">", text)
        text = re.sub(r"&amp;", "&", text)
        text = re.sub(r"&nbsp;", " ", text)
        text = re.sub(r"&quot;", '"', text)
        text = re.sub(r"&#\d+;", "", text)

        # 2.5 提取 Infobox 有效字段（必须在 ref 清理之前，否则字段值会被连带删除）
        # Infobox 格式: {{Infobox xxx\n|key = value\n|key = value\n}}
        # 提取有意义的字段值，转为正文文本，拼接在 Infobox 原位置
        _skip_infobox_keys = {
            "image",
            "image_size",
            "image_width",
            "alt",
            "caption",
            "signature",
            "signature_alt",
            "footnotes",
            "width",
            "height",
            "label",
            "header",
            "data",
            "above",
            "below",
            "subheader",
            "module",
            "embed",
            "child",
            "logo",
            "logo_size",
            "photo",
            "photo_size",
            "map",
            "map_size",
            "map_caption",
            "pushpin_map",
            "coordinates",
            "coord",
            "website",
            "url",
            "homepage",
            "box_width",
            "border",
            "color",
            "bgcolor",
            "title_bg",
            "style",
            "bodystyle",
            "headerstyle",
            "labelstyle",
            "author_abbrev_bot",
            "author_abbrev_zoo",
        }

        def _extract_infobox(match):
            """从 Infobox 中提取有效字段值，拼成可读文本"""
            block = match.group(0)
            # 标准化：wiki dump 中长行用空格填充后续字段，恢复为每个字段独占一行
            block = re.sub(r"\s{2,}\|", "\n|", block)
            values = []
            for line_match in re.finditer(
                r"^\|[ \t]*([\w _-]+?)[ \t]*=[ \t]*(.+)$", block, re.MULTILINE
            ):
                key = line_match.group(1).strip().lower().replace(" ", "_")
                value = line_match.group(2).strip()
                if key in _skip_infobox_keys or not value:
                    continue
                # 清理 value 中的标记
                value = re.sub(r"<ref[^>]*/\s*>", "", value)  # 先自闭合ref
                value = re.sub(r"<ref[^>]*>.*?</ref>", "", value, flags=re.DOTALL)
                value = re.sub(r"<[^>]+>", "", value)  # 其他HTML标签
                value = re.sub(r"<!--.*?-->", "", value)  # HTML注释
                # 循环清理嵌套模板
                prev_val = ""
                while prev_val != value:
                    prev_val = value
                    value = re.sub(r"\{\{[^{}]*\}\}", "", value)
                value = re.sub(r"\[\[[^|\]]*\|([^\]]*)\]\]", r"\1", value)
                value = re.sub(r"\[\[([^\]]*)\]\]", r"\1", value)
                value = re.sub(r"'{2,3}", "", value)
                value = value.strip()
                if value and len(value) >= 2:
                    values.append(value)
            return "\n".join(values) if values else ""

        # 匹配 {{Infobox ... }}（使用括号匹配而非正则，支持任意嵌套深度）
        def _find_and_replace_infoboxes(text):
            result = text
            search_start = 0
            while True:
                # 找到 {{Infobox 或 {{infobox 的起始位置
                idx = result.lower().find("{{infobox", search_start)
                if idx == -1:
                    break
                # 手动匹配括号找到结束位置
                depth = 0
                i = idx
                while i < len(result) - 1:
                    if result[i] == "{" and result[i + 1] == "{":
                        depth += 1
                        i += 2
                    elif result[i] == "}" and result[i + 1] == "}":
                        depth -= 1
                        i += 2
                        if depth == 0:
                            break
                    else:
                        i += 1
                if depth != 0:
                    # 括号不匹配，跳过这个 Infobox
                    search_start = idx + 2
                    continue
                # 用 _extract_infobox 处理匹配到的完整 Infobox 块
                infobox_block = result[idx:i]
                replacement = _extract_infobox(
                    type("Match", (), {"group": lambda self, n=0: infobox_block})()
                )
                result = result[:idx] + replacement + result[i:]
                search_start = idx + len(replacement)
            return result

        text = _find_and_replace_infoboxes(text)

        # 3. 移除引用标签（顺序关键：先自闭合，再配对，避免 <ref .../> 被误当开标签跨行匹配）
        text = re.sub(r"<ref[^>]*/\s*>", "", text)  # 自闭合: <ref name="x"/>
        text = re.sub(
            r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL
        )  # 配对: <ref>...</ref>

        # 4. 移除 <gallery>...</gallery>
        text = re.sub(r"<gallery[^>]*>.*?</gallery>", "", text, flags=re.DOTALL)

        # 5. 移除其他HTML标签（保留内容）
        text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
        text = re.sub(
            r"</?(?:div|span|center|small|big|sub|sup|u|s|code|pre|blockquote|table|tr|td|th|caption|thead|tbody|tfoot|li|ul|ol|dl|dt|dd|hr|p)[^>]*>",
            "",
            text,
            flags=re.IGNORECASE,
        )

        # 4.5 清理 <math>...</math> 标签
        # 数学公式对向量检索无意义，但保留其中可能的中文/数字文本
        def _clean_math(m):
            inner = m.group(1)
            # 提取其中可能有的中文文本片段
            cn_parts = re.findall(r"[\u4e00-\u9fa5]+", inner)
            # 提取关键数值（如 555.016nm, 29ppm 等）
            num_parts = re.findall(
                r"\d+(?:\.\d+)?(?:nm|ppm|km|cm|mm|m|kg|g|s|Hz|eV|GeV)?", inner
            )
            kept = " ".join(cn_parts + num_parts)
            return kept if kept.strip() else ""

        text = re.sub(r"<math>(.*?)</math>", _clean_math, text, flags=re.DOTALL)

        # 5. 清理模板 {{...}}（嵌套处理：从内到外逐层移除）
        # 先处理简单无嵌套的
        for _ in range(5):  # 最多5层嵌套
            prev = text
            # 移除信息框、导航框等大模板
            text = re.sub(
                r"\{\{(?:Infobox|Navbox|Sidebar|Portal|Coord|Cite| cite|cite|Authority control|Commons|Sister|Wayback|Webarchive|Lang|lang|IPA|noteTA|NoteTA|Redirect|Main|See|Further|Detail|Anchor|Citation|Harv|Sfn|Refn|Efn|Reflist|More footnotes|Refimprove|Unreferenced|Cleanup|Pov|Disputed|Merge|Split|Dead link|Fact|Vague|Clarify|When|Who|By whom|Citation needed|Dubious|OR|Prose|Technical|Jargon|Essay|Advert|Tone|Weasel|Peacock|Synthesis|Fanpov|Overly detailed|Too few opinions|Lead too long|Lead too short|Very long|Fiction|Plot|In-universe|In-universe character|Future product|Current|Update|As of|Outdated|Time fact|Chronology|Prose text|Textbox|Image requested|Picture requested|Photo requested|Missing image)[^}]*\}\}",
                "",
                text,
                flags=re.IGNORECASE,
            )
            # 移除剩余的 {{模板}}
            text = re.sub(r"\{\{[^{}]*\}\}", "", text)
            if text == prev:
                break

        # 6. 处理内部链接 [[link|text]] → text, [[link]] → link
        text = re.sub(
            r"\[\[(?:File|Image|文件|图像|Category|分类):[^\]]*\]\]",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\[\[[^|\]]*\|([^\]]*)\]\]", r"\1", text)  # [[link|text]] → text
        text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)  # [[link]] → link

        # 7. 处理外部链接 [url text] → text
        text = re.sub(r"\[https?://\S*\s+([^\]]*)\]", r"\1", text)
        text = re.sub(r"\[https?://\S*\]", "", text)  # 无文字的外部链接直接移除

        # 8. 移除格式标记 '''粗体''' → 粗体, ''斜体'' → 斜体
        text = re.sub(r"'{5}(.+?)'{5}", r"\1", text)  # 粗斜体
        text = re.sub(r"'{3}(.+?)'{3}", r"\1", text)  # 粗体
        text = re.sub(r"'{2}(.+?)'{2}", r"\1", text)  # 斜体

        # 9. 清理章节标题标记（保留标题文字）== 标题 == → 标题
        # 注意：这里只清理行内残留的标记，章节分割在前面已完成

        # 10. 清理列表标记
        text = re.sub(r"^[*#:;]+\s*", "", text, flags=re.MULTILINE)

        # 11. 清理缩进标记
        text = re.sub(r"^:+\s*", "", text, flags=re.MULTILINE)

        # 12. 清理表格标记（{| ... |}）
        text = re.sub(r"\{\|.*?\|\}", "", text, flags=re.DOTALL)

        # 13. 处理 Infobox 行格式（WikiExtractor展开后的 | key = value 行）
        # 对信息性字段：保留值作为正文（避免stub文章丢失关键信息）
        # 对结构性/视觉性字段：直接移除
        _skip_infobox_keys = {
            "image",
            "image_size",
            "image_width",
            "alt",
            "caption",
            "signature",
            "signature_alt",
            "footnotes",
            "width",
            "height",
            "label",
            "header",
            "data",
            "above",
            "below",
            "subheader",
            "module",
            "embed",
            "child",
            "logo",
            "logo_size",
            "photo",
            "photo_size",
            "map",
            "map_size",
            "map_caption",
            "pushpin_map",
            "coordinates",
            "coord",
            "website",
            "url",
            "homepage",
            "box_width",
            "border",
            "color",
            "bgcolor",
            "title_bg",
            "embed",
            "style",
            "bodystyle",
            "headerstyle",
            "labelstyle",
        }

        def _convert_infobox_line(match):
            key = match.group(1).strip().lower().replace(" ", "_")
            value = match.group(2).strip()
            if key in _skip_infobox_keys or not value:
                return ""
            # 清理value中残留的HTML和wiki标记
            value = re.sub(r"<[^>]+>", "", value)  # HTML标签
            value = re.sub(r"\{\{[^}]*\}\}", "", value)  # 残留模板
            value = re.sub(r"\[\[[^|\]]*\|([^\]]*)\]\]", r"\1", value)  # [[link|text]]
            value = re.sub(r"\[\[([^\]]*)\]\]", r"\1", value)  # [[link]]
            value = re.sub(r"'{2,3}", "", value)  # 粗斜体标记
            value = value.strip()
            if not value or len(value) < 2:
                return ""
            return value

        text = re.sub(
            r"^\|\s*([\w\s_-]+)\s*=\s*(.*)$",
            _convert_infobox_line,
            text,
            flags=re.MULTILINE,
        )
        # 清理独立的 | }} 或 {{ 残留行
        text = re.sub(r"^\s*\}\}\s*$", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*\{\{\s*$", "", text, flags=re.MULTILINE)
        # 清理独立的 | 行（Infobox 结尾残留）
        text = re.sub(r"^\|\s*$", "", text, flags=re.MULTILINE)

        # 清理连续空行
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 清理行首行尾空白
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        # 最终清理残留的孤立 ]] 标记
        text = re.sub(r"\]\]", "", text)
        text = re.sub(r"\[\[", "", text)

        # 清理残留的裸 Category: 行（WikiExtractor可能保留的分类标记）
        text = re.sub(r"^Category:.*$", "", text, flags=re.MULTILINE)

        return text.strip()


class ChunkProcessor:
    """百科文本分块处理器

    流程：
    1. Wiki标记深度清理
    2. 按章节标题（== xxx ==）分割
    3. 短章节合并（< min_chunk_size 的与相邻章节合并）
    4. 长章节按段落边界再分（> chunk_size）
    5. 每个分块添加上下文前缀：条目标题 + 章节标题
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        min_chunk_size: int = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.min_chunk_size = min_chunk_size or settings.MIN_CHUNK_SIZE
        self.cleaner = WikiMarkupCleaner()

    # 无信息章节标题（繁简均覆盖）：外部链接、参考资料、相关条目、注释注解等
    _boilerplate_titles = {
        "外部連結",
        "外部连结",
        "外部链接",
        "參考資料",
        "参考资料",
        "参考文献",
        "參考文獻",
        "相關條目",
        "相关条目",
        "另見",
        "另见",
        "参见",
        "參見",
        "註解",
        "注解",
        "註釋",
        "注释",
        "備註",
        "备注",
        "延伸閱讀",
        "延伸阅读",
        "拓展阅读",
        "腳註",
        "脚注",
    }

    def _remove_boilerplate_sections(self, content: str) -> str:
        """移除无信息章节（外部链接、参考资料等）

        这些章节通常只含URL、引用标记等，对检索和回答无价值。
        """
        lines = content.split("\n")
        result = []
        skip = False
        skip_level = 0

        for line in lines:
            header_match = re.match(r"^(={1,6})\s*(.+?)\s*\1\s*$", line)
            if header_match:
                level = len(header_match.group(1))
                title = header_match.group(2).strip()
                # 繁简统一判断
                title_simp = trad_to_simp(title)
                if (
                    title_simp in self._boilerplate_titles
                    or title in self._boilerplate_titles
                ):
                    skip = True
                    skip_level = level
                    continue
                elif skip and level <= skip_level:
                    # 遇到同级或更高级别标题，停止跳过
                    skip = False
                    skip_level = 0

            if not skip:
                result.append(line)

        return "\n".join(result).strip()

    def _split_by_headers(self, content: str) -> List[Tuple[int, str, str]]:
        """按章节标题分割文档

        返回: [(标题级别, 标题文本, 段落内容), ...]
        级别说明：0=文档开头（无标题），2==二级标题，3===三级标题...
        """
        lines = content.split("\n")
        sections = []
        current_level = 0
        current_title = ""
        current_content = []

        for line in lines:
            # 匹配 == 章节标题 == 或 === 子章节标题 ===
            header_match = re.match(r"^(={1,6})\s*(.+?)\s*\1\s*$", line)
            if not header_match:
                # 也匹配 Markdown 格式
                header_match = re.match(r"^(#{1,6})\s+(.+)$", line)

            if header_match:
                # 保存当前段落
                if current_content:
                    section_text = "\n".join(current_content).strip()
                    if section_text:
                        sections.append((current_level, current_title, section_text))

                # 开始新段落
                marker = header_match.group(1)
                current_level = len(marker)
                current_title = header_match.group(2).strip()
                current_content = []
            else:
                current_content.append(line)

        # 保存最后一个段落
        if current_content:
            section_text = "\n".join(current_content).strip()
            if section_text:
                sections.append((current_level, current_title, section_text))

        return sections

    def _merge_short_sections(
        self, sections: List[Tuple[int, str, str]]
    ) -> List[Tuple[int, str, str]]:
        """合并过短的章节

        规则：内容 < min_chunk_size 的章节与前一章节合并，
        保留较高级别的标题作为合并后的标题。
        """
        if not sections:
            return sections

        merged = []
        for level, title, content in sections:
            if merged and len(content) < self.min_chunk_size:
                # 与前一章节合并
                prev_level, prev_title, prev_content = merged[-1]
                # 用换行和标题拼接
                if title:
                    new_content = (
                        prev_content
                        + "\n\n"
                        + (
                            f"{'=' * min(level, 2)} {title} {'=' * min(level, 2)}"
                            if level > 0
                            else ""
                        )
                        + "\n"
                        + content
                    )
                else:
                    new_content = prev_content + "\n\n" + content
                merged[-1] = (prev_level, prev_title, new_content.strip())
            else:
                merged.append((level, title, content))

        # 向后合并：如果第一个章节（intro）较短且有后续章节，将其合并到第二个章节
        # 使用更高的阈值（chunk_size的45%），因为短 intro 独立成块缺乏上下文、检索效果差
        intro_merge_threshold = max(self.min_chunk_size, int(self.chunk_size * 0.45))
        if len(merged) >= 2 and len(merged[0][2]) < intro_merge_threshold:
            first_level, first_title, first_content = merged.pop(0)
            second_level, second_title, second_content = merged[0]
            # 将第一段内容插到第二段前面，保留第一段的标题（通常是正文/intro）
            new_content = first_content + "\n\n" + second_content
            merged[0] = (first_level, first_title, new_content.strip())

        # 再次检查：如果最后一个章节仍然过短，合并到前一个
        if len(merged) >= 2 and len(merged[-1][2]) < self.min_chunk_size:
            last_level, last_title, last_content = merged.pop()
            prev_level, prev_title, prev_content = merged[-1]
            if last_title:
                new_content = (
                    prev_content
                    + "\n\n"
                    + (
                        f"{'=' * min(last_level, 2)} {last_title} {'=' * min(last_level, 2)}"
                        if last_level > 0
                        else ""
                    )
                    + "\n"
                    + last_content
                )
            else:
                new_content = prev_content + "\n\n" + last_content
            merged[-1] = (prev_level, prev_title, new_content.strip())

        return merged

    def _split_long_section(self, content: str) -> List[str]:
        """分割过长的段落，按段落边界分块，支持重叠"""
        if len(content) <= self.chunk_size:
            return [content]

        chunks = []
        # 按段落分割
        paragraphs = re.split(r"\n\n+", content)

        current_chunk = []
        current_size = 0

        for para in paragraphs:
            para_size = len(para) + 2  # +2 for paragraph separator

            # 单段落超长，先保存current_chunk，再按句子切分该段落
            if para_size > self.chunk_size:
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
                    current_size = 0
                self._split_long_paragraph(para, chunks)
                continue

            if current_size + para_size > self.chunk_size and current_chunk:
                # 保存当前块
                chunks.append("\n\n".join(current_chunk))

                # 处理重叠
                overlap_text = "\n\n".join(current_chunk)
                overlap_start = max(0, len(overlap_text) - self.chunk_overlap)
                overlap_content = overlap_text[overlap_start:]
                current_chunk = [overlap_content] if overlap_content.strip() else []
                current_size = len(overlap_content)

            current_chunk.append(para)
            current_size += para_size

        if current_chunk:
            chunk_text = "\n\n".join(current_chunk).strip()
            if chunk_text:
                chunks.append(chunk_text)

        # 合并过短的首尾子块，防止正文/摘要段因过短被后续 min_chunk_size 过滤掉
        chunks = self._merge_short_sub_chunks(chunks)

        return chunks

    def _merge_short_sub_chunks(self, chunks: List[str]) -> List[str]:
        """合并过短的子块到相邻块

        场景：正文段（如80字的中文摘要）被段落边界切成独立子块后，
        长度 < min_chunk_size 会被 process_document 过滤掉，导致关键信息丢失。
        此方法将这些过短子块与相邻子块合并，确保不丢失内容。
        """
        if len(chunks) <= 1:
            return chunks

        merged = []
        i = 0
        while i < len(chunks):
            chunk = chunks[i]
            if len(chunk.strip()) < self.min_chunk_size:
                # 过短子块：优先向后合并，否则向前合并
                if i + 1 < len(chunks):
                    # 向后合并
                    chunks[i + 1] = chunk + "\n\n" + chunks[i + 1]
                elif merged:
                    # 向前合并（最后一个子块过短）
                    merged[-1] = merged[-1] + "\n\n" + chunk
                else:
                    # 唯一子块，保留
                    merged.append(chunk)
            else:
                merged.append(chunk)
            i += 1

        return merged

    def _split_long_paragraph(self, para: str, chunks: List[str]):
        """按句子边界切分超长段落，句子切分不够时硬截断兜底"""
        sentences = re.split(r"(?<=[。！？；.!?;\n])", para)
        sent_chunk = []
        sent_size = 0

        for sent in sentences:
            # 单句超长：硬截断
            while len(sent) > self.chunk_size:
                cut = sent[: self.chunk_size]
                if sent_chunk:
                    chunks.append("".join(sent_chunk).strip())
                    sent_chunk = []
                    sent_size = 0
                chunks.append(cut.strip())
                sent = sent[self.chunk_size - self.chunk_overlap :]

            sent_len = len(sent)
            if sent_size + sent_len > self.chunk_size and sent_chunk:
                chunks.append("".join(sent_chunk).strip())
                # 重叠
                overlap_text = "".join(sent_chunk)
                overlap_start = max(0, len(overlap_text) - self.chunk_overlap)
                overlap_content = overlap_text[overlap_start:]
                sent_chunk = [overlap_content] if overlap_content.strip() else []
                sent_size = len(overlap_content)
            sent_chunk.append(sent)
            sent_size += sent_len

        if sent_chunk:
            chunk_text = "".join(sent_chunk).strip()
            if chunk_text:
                chunks.append(chunk_text)

    def _build_context_prefix(
        self, doc_title: str, section_title: str, section_level: int
    ) -> str:
        """构建上下文前缀

        格式：条目标题 > 章节标题
        仅添加条目开头的段落不添加章节标题前缀。
        """
        parts = [trad_to_simp(doc_title)]
        if section_title and section_level > 0:
            parts.append(trad_to_simp(section_title))
        return " > ".join(parts)

    def process_document(self, doc: WikiDocument) -> List[WikiChunk]:
        """处理单个文档，生成分块列表

        完整流程：
        1. 深度清理Wiki标记
        2. 按章节标题分割
        3. 合并短章节
        4. 分割长章节
        5. 添加上下文前缀
        6. 生成WikiChunk
        """
        # Step 1: 深度清理Wiki标记
        cleaned_content = self.cleaner.clean(doc.content)

        if not cleaned_content or len(cleaned_content) < self.min_chunk_size:
            logger.debug(
                f"文档过短被跳过: title='{doc.title}', "
                f"清洗后长度={len(cleaned_content) if cleaned_content else 0}, "
                f"阈值={self.min_chunk_size}"
            )
            return []

        # Step 1.5: 移除无信息章节（外部链接、参考资料等纯导航性内容）
        cleaned_content = self._remove_boilerplate_sections(cleaned_content)

        if not cleaned_content or len(cleaned_content.strip()) < self.min_chunk_size:
            return []

        # Step 2: 按章节标题分割
        sections = self._split_by_headers(cleaned_content)

        if not sections:
            sections = [(0, doc.title, cleaned_content)]

        # Step 3: 合并短章节
        sections = self._merge_short_sections(sections)

        # Step 4 & 5: 分割长章节 + 生成chunks
        chunks = []
        chunk_index = 0

        for level, title, content in sections:
            # 构建上下文前缀
            context_prefix = self._build_context_prefix(doc.title, title, level)

            # 分割过长段落
            sub_chunks = self._split_long_section(content)

            for i, chunk_content in enumerate(sub_chunks):
                # 过滤过短的分块
                if len(chunk_content.strip()) < self.min_chunk_size:
                    continue

                # 在分块内容前添加上下文前缀（仅用于存储，向量化时用增强文本）
                final_content = f"[{context_prefix}]\n{chunk_content}"

                # 生成分块ID
                chunk_id = hashlib.md5(
                    f"{doc.doc_id}_{chunk_index}".encode("utf-8")
                ).hexdigest()[:16]

                chunk = WikiChunk(
                    doc_id=chunk_id,
                    content=final_content,
                    title=doc.title,
                    doc_type=doc.doc_type,
                    source_path=doc.source_path,
                    category=doc.category,
                    domain=doc.domain,
                    source_file=doc.source_file,
                    doc_timestamp=doc.doc_timestamp,
                    chunk_index=chunk_index,
                    parent_doc_id=doc.doc_id,
                    metadata={
                        "section_title": trad_to_simp(title),
                        "section_level": level,
                        "sub_chunk_index": i,
                        "is_split": len(sub_chunks) > 1,
                        "char_count": len(final_content),
                        "context_prefix": context_prefix,
                    },
                )
                chunks.append(chunk)
                chunk_index += 1

        # 如果所有分块都被过滤了，保留第一个原始内容块
        if not chunks and len(cleaned_content) >= self.min_chunk_size:
            chunk_id = hashlib.md5(f"{doc.doc_id}_0".encode("utf-8")).hexdigest()[:16]
            fallback_prefix = trad_to_simp(doc.title)
            fallback_content = (
                f"[{fallback_prefix}]\n{cleaned_content[: self.chunk_size]}"
            )
            chunks.append(
                WikiChunk(
                    doc_id=chunk_id,
                    content=fallback_content,
                    title=doc.title,
                    doc_type=doc.doc_type,
                    source_path=doc.source_path,
                    category=doc.category,
                    domain=doc.domain,
                    source_file=doc.source_file,
                    doc_timestamp=doc.doc_timestamp,
                    chunk_index=0,
                    parent_doc_id=doc.doc_id,
                    metadata={
                        "char_count": len(fallback_content),
                        "context_prefix": fallback_prefix,
                    },
                )
            )

        return chunks

    def process_documents(self, documents: List[WikiDocument]) -> List[WikiChunk]:
        """批量处理文档"""
        all_chunks = []
        for i, doc in enumerate(documents):
            chunks = self.process_document(doc)
            all_chunks.extend(chunks)
            if (i + 1) % 10000 == 0:
                print(
                    f"  已分块 {i + 1}/{len(documents)} 篇文档, 累计 {len(all_chunks)} 个分块"
                )
        return all_chunks
