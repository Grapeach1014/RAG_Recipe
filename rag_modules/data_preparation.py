"""
数据准备模块（优化版：支持异步并行处理）
"""

import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any
import uuid
import json

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class DataPreparationModule:
    """数据准备模块 - 负责文档加载、清洗、分块、统计"""

    def __init__(self, data_path: str):
        """
        初始化数据准备模块
        Args:
            data_path: 数据文件夹路径
        """
        self.data_path = data_path
        self.documents: List[Document] = []  # 父文档（完整食谱）
        self.chunks: List[Document] = []     # 子文档（分块后）
        self.parent_child_map: Dict[str, str] = {}  # 子块ID -> 父文档ID

    # ----------------------------------------------------------------------
    # 并行加载文档
    # ----------------------------------------------------------------------
    def load_documents(self, max_workers: int = 8) -> List[Document]:
        """
        并行加载Markdown文档

        Args:
            max_workers: 并行线程数（默认8）

        Returns:
            加载的文档列表
        """
        logger.info(f"正在从 {self.data_path} 并行加载文档...")

        data_path_obj = Path(self.data_path)
        md_files = list(data_path_obj.rglob("*.md"))
        documents = []

        def read_file(md_file: Path) -> Document:
            """
            单文件读取任务：读取内容并生成 Document
            """
            try:
                # 读取文件内容
                content = md_file.read_text(encoding="utf-8")

                # 基于相对路径生成稳定 parent_id
                data_root = Path(self.data_path).resolve()
                try:
                    relative_path = md_file.resolve().relative_to(data_root).as_posix()
                except Exception:
                    relative_path = md_file.as_posix()
                parent_id = hashlib.md5(relative_path.encode("utf-8")).hexdigest()

                # 构造 Document
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": str(md_file),
                        "parent_id": parent_id,
                        "doc_type": "parent"
                    }
                )

                # 增强元数据（分类、菜名、难度）
                self._enhance_metadata(doc)
                return doc

            except Exception as e:
                logger.warning(f"读取文件 {md_file} 失败: {e}")
                return None

        # 多线程读取所有文件
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(read_file, md_file) for md_file in md_files]
            for future in as_completed(futures):
                doc = future.result()
                if doc:
                    documents.append(doc)

        self.documents = documents
        logger.info(f"成功并行加载 {len(documents)} 个文档")
        return documents

    # ----------------------------------------------------------------------
    # 并行文档分块
    # ----------------------------------------------------------------------
    def chunk_documents(self, max_workers: int = 4) -> List[Document]:
        """
        并行进行Markdown结构感知分块

        Args:
            max_workers: 并行进程数（默认4）

        Returns:
            分块后的文档列表
        """
        logger.info("正在进行Markdown结构感知分块（并行）...")

        if not self.documents:
            raise ValueError("请先加载文档")

        def split_doc(doc: Document):
            """
            单文档分块任务：Markdown标题感知切分
            """
            try:
                splitter = MarkdownHeaderTextSplitter(
                    headers_to_split_on=[
                        ("#", "主标题"),
                        ("##", "二级标题"),
                        ("###", "三级标题")
                    ],
                    strip_headers=False
                )

                md_chunks = splitter.split_text(doc.page_content)

                # 如果文档没有分块，至少返回整个文档
                if not md_chunks:
                    return [doc]

                # 为每个子块添加元数据
                for i, chunk in enumerate(md_chunks):
                    child_id = str(uuid.uuid4())
                    chunk.metadata.update(doc.metadata)
                    chunk.metadata.update({
                        "chunk_id": child_id,
                        "parent_id": doc.metadata["parent_id"],
                        "doc_type": "child",
                        "chunk_index": i
                    })
                return md_chunks

            except Exception as e:
                logger.warning(f"文档 {doc.metadata.get('source', '未知')} 分块失败: {e}")
                return [doc]  # 回退：直接返回原文档

        chunks = []
        # 使用多进程并行分块
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = executor.map(split_doc, self.documents)
            for md_chunks in results:
                chunks.extend(md_chunks)

        # 全局补充索引和大小信息
        for i, chunk in enumerate(chunks):
            chunk.metadata['batch_index'] = i
            chunk.metadata['chunk_size'] = len(chunk.page_content)

        self.chunks = chunks
        logger.info(f"并行Markdown分块完成，共生成 {len(chunks)} 个chunk")
        return chunks

    # ----------------------------------------------------------------------
    # 元数据增强
    # ----------------------------------------------------------------------
    def _enhance_metadata(self, doc: Document):
        """
        增强文档元数据（分类、菜名、难度）
        """
        file_path = Path(doc.metadata.get('source', ''))
        path_parts = file_path.parts

        # 分类映射表
        category_mapping = {
            'meat_dish': '荤菜',
            'vegetable_dish': '素菜',
            'soup': '汤品',
            'dessert': '甜品',
            'breakfast': '早餐',
            'staple': '主食',
            'aquatic': '水产',
            'condiment': '调料',
            'drink': '饮品'
        }

        doc.metadata['category'] = '其他'
        for key, value in category_mapping.items():
            if key in path_parts:
                doc.metadata['category'] = value
                break

        # 菜品名称
        doc.metadata['dish_name'] = file_path.stem

        # 难度判断
        content = doc.page_content
        if '★★★★★' in content:
            doc.metadata['difficulty'] = '非常困难'
        elif '★★★★' in content:
            doc.metadata['difficulty'] = '困难'
        elif '★★★' in content:
            doc.metadata['difficulty'] = '中等'
        elif '★★' in content:
            doc.metadata['difficulty'] = '简单'
        elif '★' in content:
            doc.metadata['difficulty'] = '非常简单'
        else:
            doc.metadata['difficulty'] = '未知'

    # ----------------------------------------------------------------------
    # 统计、过滤、导出等功能（保持不变）
    # ----------------------------------------------------------------------
    def filter_documents_by_category(self, category: str) -> List[Document]:
        return [doc for doc in self.documents if doc.metadata.get('category') == category]

    def filter_documents_by_difficulty(self, difficulty: str) -> List[Document]:
        return [doc for doc in self.documents if doc.metadata.get('difficulty') == difficulty]

    def get_statistics(self) -> Dict[str, Any]:
        if not self.documents:
            return {}
        categories, difficulties = {}, {}
        for doc in self.documents:
            categories[doc.metadata.get('category', '未知')] = categories.get(doc.metadata.get('category', '未知'), 0) + 1
            difficulties[doc.metadata.get('difficulty', '未知')] = difficulties.get(doc.metadata.get('difficulty', '未知'), 0) + 1
        return {
            'total_documents': len(self.documents),
            'total_chunks': len(self.chunks),
            'categories': categories,
            'difficulties': difficulties,
            'avg_chunk_size': sum(c.metadata.get('chunk_size', 0) for c in self.chunks) / len(self.chunks) if self.chunks else 0
        }

    def export_metadata(self, output_path: str):
        metadata_list = []
        for doc in self.documents:
            metadata_list.append({
                'source': doc.metadata.get('source'),
                'dish_name': doc.metadata.get('dish_name'),
                'category': doc.metadata.get('category'),
                'difficulty': doc.metadata.get('difficulty'),
                'content_length': len(doc.page_content)
            })
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_list, f, ensure_ascii=False, indent=2)
        logger.info(f"元数据已导出到: {output_path}")

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        parent_relevance, parent_docs_map = {}, {}
        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_id")
            if parent_id:
                parent_relevance[parent_id] = parent_relevance.get(parent_id, 0) + 1
                if parent_id not in parent_docs_map:
                    for doc in self.documents:
                        if doc.metadata.get("parent_id") == parent_id:
                            parent_docs_map[parent_id] = doc
                            break
        sorted_parent_ids = sorted(parent_relevance.keys(), key=lambda x: parent_relevance[x], reverse=True)
        parent_docs = [parent_docs_map[pid] for pid in sorted_parent_ids if pid in parent_docs_map]
        return parent_docs