import os
import json
import pickle
import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer


# 按段落切块，每块不超过 max_tokens 个字（粗略估算）
def _chunk_text(text: str, max_chars: int = 300, overlap: int = 50) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) < max_chars:
            current += "\n" + para if current else para
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)

    # 加 overlap：前一块的尾巴拼到后一块开头
    if overlap > 0 and len(chunks) > 1:
        merged = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:] if len(chunks[i - 1]) > overlap else chunks[i - 1]
            merged.append(tail + "\n" + chunks[i])
        chunks = merged

    return chunks


class SimpleRAG:
    """
    简易 RAG：基于 sentence-transformers 本地语义检索。
    用法：
        rag = SimpleRAG()
        rag.load_directory("knowledge/")   # 首次运行，编码后自动缓存
        rag.load_cache()                   # 后续直接从缓存加载
        results = rag.query("低通滤波器")   # 检索
    """

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", cache_dir: str = "knowledge_cache"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.model = None
        self.chunks: List[str] = []
        self.vectors: Optional[np.ndarray] = None

    def _lazy_load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def _cache_path(self, name: str) -> str:
        return os.path.join(self.cache_dir, name)

    def load_directory(self, dir_path: str):
        """
        读取 knowledge/ 下所有 .md / .txt 文件，切块、编码、缓存。
        """
        self._lazy_load_model()

        all_chunks = []
        if not os.path.isdir(dir_path):
            print(f"[RAG] 知识目录 {dir_path} 不存在，跳过。")
            return

        for fname in os.listdir(dir_path):
            fpath = os.path.join(dir_path, fname)
            if not (fname.endswith(".md") or fname.endswith(".txt")):
                continue
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
            chunks = _chunk_text(text)
            all_chunks.extend(chunks)
            print(f"[RAG] 读取 {fname}: {len(chunks)} 个片段")

        if not all_chunks:
            print("[RAG] 没有找到知识内容。")
            return

        self.chunks = all_chunks
        print(f"[RAG] 编码 {len(self.chunks)} 个片段...")
        self.vectors = self.model.encode(self.chunks, show_progress_bar=True)
        self._save_cache()
        print(f"[RAG] 编码完成，已缓存到 {self.cache_dir}/")

    def _save_cache(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self._cache_path("chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)
        with open(self._cache_path("vectors.pkl"), "wb") as f:
            pickle.dump(self.vectors, f)
        meta = {"model": self.model_name}
        with open(self._cache_path("meta.json"), "w") as f:
            json.dump(meta, f)

    def load_cache(self) -> bool:
        """从缓存加载，成功返回 True。"""
        try:
            with open(self._cache_path("chunks.json"), "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            with open(self._cache_path("vectors.pkl"), "rb") as f:
                self.vectors = pickle.load(f)
            print(f"[RAG] 从缓存加载 {len(self.chunks)} 个片段")
            return True
        except (FileNotFoundError, pickle.UnpicklingError, json.JSONDecodeError):
            return False

    def query(self, query_text: str, k: int = 3) -> str:
        """
        检索与 query_text 最相关的 k 个知识片段，拼接返回。
        """
        if self.vectors is None or len(self.chunks) == 0:
            return ""

        self._lazy_load_model()
        q_vec = self.model.encode([query_text], show_progress_bar=False)[0]

        # 余弦相似度
        scores = np.dot(self.vectors, q_vec) / (
            np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(q_vec) + 1e-10
        )
        top_idx = np.argsort(scores)[-k:][::-1]

        results = []
        for i in top_idx:
            results.append(f"[相关度 {scores[i]:.3f}] {self.chunks[i]}")
        return "\n\n---\n\n".join(results)
