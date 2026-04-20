"""Wikipedia数据加载器

解析WikiExtractor输出的文本文件，提取百科条目正文和元数据。
支持从Wiki XML dumps解析后的目录结构加载。
"""

import os
import re
import json
import hashlib
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from config.settings import settings


@dataclass
class WikiDocument:
    """百科条目文档"""
    doc_id: str
    title: str
    content: str
    doc_type: str = "article"           # article / redirect / disambiguation
    source_path: str = ""               # 源文件路径
    category: str = ""                  # 内容分类（从Wiki分类提取）
    domain: str = ""                    # 所属领域
    source_file: str = ""               # 源文件名
    doc_timestamp: int = 0              # 最后编辑时间（Unix时间戳）
    metadata: Dict[str, Any] = field(default_factory=dict)


class WikiLoader:
    """Wikipedia数据加载器

    支持两种数据源：
    1. WikiExtractor 输出的目录结构（多个子目录下的文本文件）
    2. 预处理后的JSON/CSV文件
    """

    # 领域关键词映射（引用公共配置）
    DOMAIN_KEYWORDS = settings.DOMAIN_KEYWORDS

    def __init__(self, raw_dir: str = None, processed_dir: str = None):
        self.raw_dir = raw_dir or settings.RAW_DIR
        self.processed_dir = processed_dir or settings.PROCESSED_DIR

    def _generate_doc_id(self, title: str, source_path: str = "") -> str:
        """生成文档ID"""
        raw = f"{title}_{source_path}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]

    def _infer_domain(self, title: str, content: str, categories: List[str]) -> str:
        """根据标题、内容和分类推断所属领域"""
        text = f"{title} {' '.join(categories)} {content[:500]}"
        domain_scores = {}
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text)
            domain_scores[domain] = score

        best_domain = max(domain_scores, key=domain_scores.get)
        return best_domain if domain_scores[best_domain] > 0 else "生活百科"

    def _detect_doc_type(self, title: str, content: str) -> str:
        """检测文档类型"""
        if "可能指" in content[:100] or "可以指" in content[:100]:
            return "disambiguation"
        if content.strip().startswith("#REDIRECT") or content.strip().startswith("#重定向"):
            return "redirect"
        return "article"

    def _extract_categories(self, content: str) -> List[str]:
        """从内容中提取Wiki分类"""
        categories = []
        # WikiExtractor输出的分类格式：[[Category:XXX]] 或分类标记
        patterns = [
            r'\[\[Category:([^\]]+)\]\]',
            r'\[\[分类:([^\]]+)\]\]',
            r'<!-- Category: ([^-]+) -->',
        ]
        for pattern in patterns:
            matches = re.findall(pattern, content)
            categories.extend(matches)
        return list(set(categories))

    def _parse_wikiextractor_file(self, file_path: str, max_docs: int = 0) -> List[WikiDocument]:
        """解析WikiExtractor输出的单个文本文件

        复用 stream_file 流式解析，避免重复代码。

        Args:
            file_path: 文件路径
            max_docs: 最大加载文档数（0=全部）
        """
        documents = []
        for doc in self.stream_file(file_path):
            documents.append(doc)
            if max_docs > 0 and len(documents) >= max_docs:
                break
        return documents

    def _parse_simple_text(self, file_path: str) -> List[WikiDocument]:
        """解析简单文本格式（非WikiExtractor格式，每篇以空行分隔，首行为标题）"""
        documents = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='gb18030') as f:
                    content = f.read()
            except Exception:
                return []

        # 按双空行分割
        blocks = re.split(r'\n{2,}', content.strip())

        current_title = None
        current_body = []

        for block in blocks:
            lines = block.strip().split('\n')
            if len(lines) == 1 and len(lines[0]) < 50:
                # 短行视为标题
                if current_title and current_body:
                    body = '\n'.join(current_body).strip()
                    if len(body) >= settings.MIN_CHUNK_SIZE:
                        categories = self._extract_categories(body)
                        domain = self._infer_domain(current_title, body, categories)
                        doc_id = self._generate_doc_id(current_title, file_path)
                        rel_path = os.path.relpath(file_path, self.raw_dir)

                        doc = WikiDocument(
                            doc_id=doc_id,
                            title=current_title,
                            content=body,
                            source_path=rel_path,
                            category=categories[0] if categories else "",
                            domain=domain,
                            source_file=os.path.basename(file_path),
                        )
                        documents.append(doc)

                current_title = lines[0].strip()
                current_body = []
            else:
                current_body.append(block)

        # 处理最后一段
        if current_title and current_body:
            body = '\n'.join(current_body).strip()
            if len(body) >= settings.MIN_CHUNK_SIZE:
                categories = self._extract_categories(body)
                domain = self._infer_domain(current_title, body, categories)
                doc_id = self._generate_doc_id(current_title, file_path)
                rel_path = os.path.relpath(file_path, self.raw_dir)

                doc = WikiDocument(
                    doc_id=doc_id,
                    title=current_title,
                    content=body,
                    source_path=rel_path,
                    category=categories[0] if categories else "",
                    domain=domain,
                    source_file=os.path.basename(file_path),
                )
                documents.append(doc)

        return documents

    def load_file(self, file_path: str, max_docs: int = 0) -> List[WikiDocument]:
        """加载单个文件，自动检测格式"""
        # 尝试WikiExtractor格式
        documents = self._parse_wikiextractor_file(file_path, max_docs=max_docs)
        if documents:
            return documents

        # 回退到简单文本格式
        return self._parse_simple_text(file_path)

    def load_directory(self, dir_path: str = None, max_docs: int = 0) -> List[WikiDocument]:
        """加载目录下所有文本文件

        Args:
            dir_path: 数据目录路径
            max_docs: 最大加载文档数（0=全部），用于调试
        """
        dir_path = dir_path or self.raw_dir
        if not os.path.exists(dir_path):
            print(f"数据目录不存在: {dir_path}")
            return []

        all_documents = []
        file_count = 0
        for root, dirs, files in os.walk(dir_path):
            for file in sorted(files):
                if not file.endswith(('.txt', '.json', '.xml')):
                    continue
                # 跳过汇总文件
                if file == 'parse_summary.json':
                    continue

                file_path = os.path.join(root, file)
                file_count += 1
                try:
                    remaining = max(0, max_docs - len(all_documents)) if max_docs > 0 else 0
                    docs = self.load_file(file_path, max_docs=remaining if remaining > 0 else 0)
                    all_documents.extend(docs)
                    if file_count % 10 == 0:
                        print(f"  已加载 {file_count} 个文件, {len(all_documents)} 个条目")
                except Exception as e:
                    print(f"加载文件失败 {file_path}: {e}")

                if max_docs > 0 and len(all_documents) >= max_docs:
                    break
            if max_docs > 0 and len(all_documents) >= max_docs:
                break

        print(f"共加载 {len(all_documents)} 个百科条目（来自 {file_count} 个文件）")
        return all_documents[:max_docs] if max_docs > 0 else all_documents

    def stream_file(self, file_path: str):
        """逐文档流式解析单个文件（生成器）

        真正的流式：每解析出一个WikiDocument就立即yield，
        不会将整个文件加载到内存。适合处理GB级大文件。
        """
        in_doc = False
        current_title = ""
        current_url = ""
        current_id = ""
        current_lines = []

        try:
            opener = open(file_path, 'r', encoding='utf-8')
        except UnicodeDecodeError:
            try:
                opener = open(file_path, 'r', encoding='gb18030')
            except Exception:
                return

        with opener as f:
            for line in f:
                line = line.rstrip('\n')

                if not in_doc:
                    m = re.match(
                        r'<doc\s+id="(\d+)"\s+title="([^"]+)"(?:\s+url="([^"]*)")?\s*>',
                        line
                    )
                    if m:
                        in_doc = True
                        current_id = m.group(1)
                        current_title = m.group(2)
                        current_url = m.group(3) or ""
                        current_lines = []
                elif line.strip() == '</doc>':
                    in_doc = False
                    body = '\n'.join(current_lines).strip()

                    # 过滤重定向和过短页面
                    doc_type = self._detect_doc_type(current_title, body)
                    if doc_type == "redirect":
                        continue
                    if len(body) < settings.MIN_CHUNK_SIZE:
                        continue

                    # 提取分类
                    categories = self._extract_categories(body)

                    # 清理正文
                    body = re.sub(r'\[\[Category:[^\]]+\]\]', '', body)
                    body = re.sub(r'\[\[分类:[^\]]+\]\]', '', body)
                    body = re.sub(r'<!-- Category: [^-]+ -->', '', body)
                    body = re.sub(r'\n{3,}', '\n\n', body).strip()

                    # 推断领域
                    domain = self._infer_domain(current_title, body, categories)

                    # 生成文档ID
                    doc_id = self._generate_doc_id(current_title, file_path)
                    rel_path = os.path.relpath(file_path, self.raw_dir)

                    doc = WikiDocument(
                        doc_id=doc_id,
                        title=current_title,
                        content=body,
                        doc_type=doc_type,
                        source_path=rel_path,
                        category=categories[0] if categories else "",
                        domain=domain,
                        source_file=os.path.basename(file_path),
                        metadata={
                            "wiki_id": current_id,
                            "url": current_url,
                            "categories": categories,
                            "char_count": len(body),
                        }
                    )
                    yield doc
                else:
                    current_lines.append(line)

    def stream_directory(self, dir_path: str = None, batch_size: int = 1000):
        """流式加载目录（生成器），避免大数据集OOM

        使用stream_file逐文档流式解析，按batch_size批量yield。
        """
        dir_path = dir_path or self.raw_dir
        if not os.path.exists(dir_path):
            print(f"数据目录不存在: {dir_path}")
            return

        batch = []
        file_count = 0
        for root, dirs, files in os.walk(dir_path):
            for file in sorted(files):
                if not file.endswith(('.txt', '.json', '.xml')):
                    continue
                if file == 'parse_summary.json':
                    continue

                file_path = os.path.join(root, file)
                file_count += 1
                try:
                    for doc in self.stream_file(file_path):
                        batch.append(doc)
                        if len(batch) >= batch_size:
                            yield batch
                            batch = []
                except Exception as e:
                    print(f"加载文件失败 {file_path}: {e}")

        if batch:
            yield batch

        print(f"流式加载完成，共处理 {file_count} 个文件")

    def load_processed_json(self, json_path: str = None) -> List[WikiDocument]:
        """加载预处理后的JSON文件"""
        json_path = json_path or os.path.join(self.processed_dir, "wiki_chunks.json")
        if not os.path.exists(json_path):
            print(f"JSON文件不存在: {json_path}")
            return []

        documents = []
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        for item in data:
            doc = WikiDocument(
                doc_id=item.get("doc_id", ""),
                title=item.get("title", ""),
                content=item.get("content", ""),
                doc_type=item.get("doc_type", "article"),
                source_path=item.get("source_path", ""),
                category=item.get("category", ""),
                domain=item.get("domain", ""),
                source_file=item.get("source_file", ""),
                doc_timestamp=item.get("doc_timestamp", 0),
                metadata=item.get("metadata", {}),
            )
            documents.append(doc)

        print(f"从JSON加载 {len(documents)} 个条目")
        return documents

    def save_processed_json(self, documents: List[WikiDocument], json_path: str = None):
        """保存处理后的文档为JSON"""
        json_path = json_path or os.path.join(self.processed_dir, "wiki_docs.json")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)

        data = []
        for doc in documents:
            data.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "doc_type": doc.doc_type,
                "source_path": doc.source_path,
                "category": doc.category,
                "domain": doc.domain,
                "source_file": doc.source_file,
                "doc_timestamp": doc.doc_timestamp,
                "metadata": doc.metadata,
            })

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"已保存 {len(data)} 个条目到 {json_path}")
