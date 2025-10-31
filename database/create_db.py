import os
import tempfile
import re
import sys
import logging
from dotenv import load_dotenv, find_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Union, Optional
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
    CSVLoader,
    TextLoader
)
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    SentenceTransformersTokenTextSplitter,
)
from langchain_chroma import Chroma
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from embedding.call_embedding import get_embedding

# ==================== #
# 全局配置参数
# ==================== #
DEFAULT_DB_PATH = '../knowledge_db' 
DEFAULT_PERSIST_PATH = '../vector_db/Chroma'
DEFAULT_EMBEDDING_MODEL = 'm3e'
DEFAULT_LOG_PATH = './build_db.log'

# ==================== #
# 日志配置
# ==================== #
def setup_logger(
    log_path: str = DEFAULT_LOG_PATH
):
    """
    配置日志系统
    """
    logger = logging.getLogger("RAG_DB_Builder")
    logger.setLevel(logging.INFO)

    # 避免重复添加 handler
    if logger.hasHandlers():
        logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    # 控制台输出
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # 文件输出
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


logger = setup_logger()


# ==================== #
# 文件加载模块
# ==================== #
def file_loader(
    path: Union[str, tempfile._TemporaryFileWrapper],
    exclude_pattern: str = r"不存在|风控",
    allowed_types: List[str] = None,
) -> List:
    """
    递归加载目录或文件，返回文档加载器列表
    
    Args:
        path (str or tempfile): 文件或目录路径
        exclude_pattern (str): 排除文件名的正则模式
        allowed_types (List[str]): 允许加载的文件类型（默认支持 pdf/md/txt/csv/docx/doc）

    Returns:
        List: 已实例化的加载器对象列表
    """
    if isinstance(path, tempfile._TemporaryFileWrapper):
        path = path.name

    if allowed_types is None:
        allowed_types = ['.pdf', '.md', '.txt', '.csv', '.docx', '.doc']

    loaders = []
    if not os.path.exists(path):
        logger.warning(f"路径不存在: {path}")
        return loaders

    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for fname in files:
                fpath = os.path.join(root, fname)
                loaders.extend(file_loader(fpath, exclude_pattern, allowed_types))
        return loaders

    ext = os.path.splitext(path)[1].lower()
    if ext not in allowed_types:
        return loaders

    try:
        if ext == '.pdf':
            loaders.append(PyMuPDFLoader(path))
        elif ext == '.md':
            if not re.search(exclude_pattern, path):
                loaders.append(UnstructuredMarkdownLoader(path))
        elif ext == '.txt':
            loaders.append(TextLoader(path, encoding='utf-8'))
        elif ext in ['.docx', '.doc']:
            loaders.append(UnstructuredWordDocumentLoader(path))
        elif ext == '.csv':
            loaders.append(CSVLoader(path))
    except Exception as e:
        logger.error(f"加载文件失败: {path}, 错误: {e}")

    return loaders

# ==================== #
# 文本分割模块
# ==================== #
def get_text_splitter(
    mode: str = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 150,
):
    """
    支持多种分割策略：
    - recursive: 递归字符切分
    - character: 按字符粗切
    - token: 基于句向量模型的 token 切分
    - sentence: 按句号/段落
    """
    if mode == "recursive":
        return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif mode == "character":
        return CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif mode == "token":
        return SentenceTransformersTokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif mode == "sentence":
        return CharacterTextSplitter(separator="\n", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        raise ValueError(f"未知分割模式: {mode}")

# ==================== #
# 文档向量化与数据库构建模块
# ==================== #
def create_db_info(
    files: Union[str, List[str]] = DEFAULT_DB_PATH,
    embeddings: str = DEFAULT_EMBEDDING_MODEL,
    persist_directory: str = DEFAULT_PERSIST_PATH,
):
    """
    对外暴露的入口：创建向量数据库。
    
    Args:
        files: 存放文件的路径
        embeddings: 编码嵌入的模型
        persist_directory: 存放向量数据的路径
    """
    if embeddings not in ['openai', 'm3e', 'zhipuai']:
        raise ValueError(f"[Error] 不支持的嵌入模型: {embeddings}")
    create_db(files, embeddings, persist_directory)
    # print(f"[Info] 向量数据库创建完成 → {persist_directory}")

def create_db(
    files: Union[str, List[str]] = DEFAULT_DB_PATH,
    persist_directory: str = DEFAULT_PERSIST_PATH,
    embeddings: Union[str, object] = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 500,
    chunk_overlap: int = 150,
    split_mode: str = "recursive",
    max_workers: int = 4,
):
    """
    加载文件 → 文本切分 → 嵌入 → 创建 Chroma 向量数据库
    
    Args:
        file: 存放文件的路径
        embeddings: 编码嵌入的模型
        persist_directory: 存放向量数据的路径
        
    Returns:
        vector_db: 向量数据库

    Raises:
        valueerror: 输入文件路径不存在
    """
    if not files:
        raise ValueError("Cannot load empty file: 'files' is None")
    if isinstance(files, str):
        files = [files]

    # === Step 1. 文件加载（并行）===
    all_docs = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_load_single_path, f): f for f in files}
        for future in as_completed(futures):
            fpath = futures[future]
            try:
                result = future.result()
                all_docs.extend(result)
                logger.info(f"文件加载完成: {fpath}")
            except Exception as e:
                logger.error(f"文件加载失败: {fpath}, 错误: {e}")

    if not all_docs:
        raise RuntimeError("[Error] 未找到任何可加载文档")
    
    # === Step 2. 文本切分 ===
    splitter = get_text_splitter(mode=split_mode, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_docs = splitter.split_documents(all_docs)
    logger.info(f"文本切分完成，共 {len(split_docs)} 个片段")

    # === Step 3. 嵌入模型 ===
    if isinstance(embeddings, str):
        embeddings = get_embedding(embeddings)

    # === Step 4. 创建数据库 ===
    vector_db = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=persist_directory,
    )

    logger.info(f"成功创建 Chroma 向量数据库，共计 {len(split_docs)} 条文档，路径：{persist_directory}")
    return vector_db

def _load_single_path(
    path: Union[str, tempfile._TemporaryFileWrapper]
):
    """
    辅助函数：加载单个路径下的所有文档
    """
    docs = []
    loaders = file_loader(path)
    for loader in loaders:
        try:
            docs.extend(loader.load())
        except Exception as e:
            logger.error(f"文件解析失败: {path}, 错误: {e}")
    return docs

def load_knowledge_db(
    path: str = DEFAULT_PERSIST_PATH,
    embeddings: Union[str, object] = DEFAULT_EMBEDDING_MODEL,
):
    """
    加载向量数据库

    Args:
        path: 存放向量数据库的路径
        embeddings: 向量数据库使用的 embeddings 模型

    Returns:
        vector_db: 载入的数据库
    """
    if isinstance(embeddings, str):
        embeddings = get_embedding(embeddings)

    if not os.path.exists(path):
        raise FileNotFoundError(f"[Error] 向量数据库路径不存在: {path}")

    vector_db = Chroma(persist_directory=path, embedding_function=embeddings)
    logger.info(f"成功加载 Chroma 数据库 → {path}")
    return vector_db

# ==================== #
# 程序入口
# ==================== #
if __name__ == '__main__':
    create_db(
        embeddings=DEFAULT_EMBEDDING_MODEL,
        split_mode="recursive",   # 可选: recursive, character, token, sentence
        max_workers=8,        # 并行线程数
    )
