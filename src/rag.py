import os
import json
import pickle
import numpy as np
from typing import List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer


# 按段落切块，每块不超过 max_chars 个字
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
    简易 RAG：优先使用 TF-IDF（零延迟加载），可选 SentenceTransformer 升级。
    用法：
        rag = SimpleRAG()
        rag.load_directory("knowledge/")   # 首次运行，编码后自动缓存
        rag.load_cache()                   # 后续直接从缓存加载
        results = rag.query("低通滤波器")   # 检索
    """

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", cache_dir: str = "knowledge_cache"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.chunks: List[str] = []
        self._vectors = None       # TF-IDF 向量 (csr_matrix)
        self._vectorizer = None    # TfidfVectorizer 实例
        self._semantic_model = None  # SentenceTransformer 实例（可选）
        self._semantic_vectors = None  # ST 编码向量
        self._semantic_loaded = False

        # 强制离线模式（防止 SentenceTransformer 连外网）
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    def _init_tfidf(self):
        """初始化 TF-IDF 向量器（字符级 n-gram，适合中文）。"""
        if self._vectorizer is not None:
            return
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            max_features=20000,
            sublinear_tf=True,
        )

    def _load_semantic_model(self):
        """尝试加载 SentenceTransformer（失败不阻塞）。"""
        if self._semantic_loaded:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._semantic_model = SentenceTransformer(self.model_name)
            self._semantic_loaded = True
            print("[RAG] SentenceTransformer 加载成功")
        except Exception as e:
            print(f"[RAG] SentenceTransformer 跳过 ({e})，仅使用 TF-IDF")
            self._semantic_loaded = False

    def _cache_path(self, name: str) -> str:
        return os.path.join(self.cache_dir, name)

    def load_directory(self, dir_path: str):
        """
        读取 knowledge/ 下所有 .md / .txt 文件，切块、编码、缓存。
        """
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
        print(f"[RAG] 编码 {len(self.chunks)} 个片段 (TF-IDF)...")
        self._init_tfidf()
        self._vectors = self._vectorizer.fit_transform(self.chunks)

        # 尝试加载语义模型用于后续升级
        self._load_semantic_model()
        if self._semantic_loaded:
            self._semantic_vectors = self._semantic_model.encode(self.chunks, show_progress_bar=True)

        self._save_cache()
        print(f"[RAG] 编码完成，已缓存到 {self.cache_dir}/")

    def _save_cache(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self._cache_path("chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)
        # TF-IDF 向量
        with open(self._cache_path("vectors.pkl"), "wb") as f:
            pickle.dump(self._vectors, f)
        # TF-IDF 向量器
        with open(self._cache_path("vectorizer.pkl"), "wb") as f:
            pickle.dump(self._vectorizer, f)
        # 语义编码（如有）
        if self._semantic_loaded and self._semantic_vectors is not None:
            with open(self._cache_path("semantic_vectors.pkl"), "wb") as f:
                pickle.dump(self._semantic_vectors, f)
        meta = {"model": self.model_name}
        with open(self._cache_path("meta.json"), "w") as f:
            json.dump(meta, f)

    def load_cache(self) -> bool:
        """从缓存加载，成功返回 True。"""
        try:
            with open(self._cache_path("chunks.json"), "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            # 新版缓存：TF-IDF 向量 + vectorizer
            vp = self._cache_path("vectorizer.pkl")
            if os.path.exists(vp):
                with open(vp, "rb") as f:
                    self._vectorizer = pickle.load(f)
                with open(self._cache_path("vectors.pkl"), "rb") as f:
                    self._vectors = pickle.load(f)
            else:
                # 旧版缓存兼容：从 chunks 重建 TF-IDF
                print("[RAG] 检测到旧缓存，重建 TF-IDF 索引...")
                self._init_tfidf()
                self._vectors = self._vectorizer.fit_transform(self.chunks)
                self._save_cache()

            # 尝试加载语义缓存
            try:
                svp = self._cache_path("semantic_vectors.pkl")
                if os.path.exists(svp):
                    with open(svp, "rb") as f:
                        self._semantic_vectors = pickle.load(f)
                    self._semantic_loaded = True
                    self._load_semantic_model()
            except (FileNotFoundError, pickle.UnpicklingError):
                pass

            print(f"[RAG] 从缓存加载 {len(self.chunks)} 个片段")
            return True
        except (FileNotFoundError, pickle.UnpicklingError, json.JSONDecodeError):
            return False

    def query(self, query_text: str, k: int = 3) -> str:
        """
        检索与 query_text 最相关的 k 个知识片段，拼接返回。
        先尝试语义检索（如果模型可用），否则用 TF-IDF。
        """
        if self._vectors is None or len(self.chunks) == 0:
            return ""

        # 优先语义检索
        if self._semantic_loaded and self._semantic_vectors is not None:
            try:
                return self._query_semantic(query_text, k)
            except Exception as e:
                print(f"[RAG] 语义检索失败，降级到 TF-IDF: {e}")

        # TF-IDF 检索
        return self._query_tfidf(query_text, k)

    def _query_tfidf(self, query_text: str, k: int = 3) -> str:
        """TF-IDF 检索。"""
        self._init_tfidf()
        q_vec = self._vectorizer.transform([query_text])
        scores = (q_vec @ self._vectors.T).toarray()[0]
        top_idx = np.argsort(scores)[-k:][::-1]

        results = []
        for i in top_idx:
            results.append(f"[相关度 {scores[i]:.3f}] {self.chunks[i]}")
        return "\n\n---\n\n".join(results)

    def _query_semantic(self, query_text: str, k: int = 3) -> str:
        """SentenceTransformer 语义检索。"""
        if not self._semantic_loaded or self._semantic_model is None:
            return ""
        q_vec = self._semantic_model.encode([query_text], show_progress_bar=False)[0]
        scores = np.dot(self._semantic_vectors, q_vec) / (
            np.linalg.norm(self._semantic_vectors, axis=1) * np.linalg.norm(q_vec) + 1e-10
        )
        top_idx = np.argsort(scores)[-k:][::-1]
        results = []
        for i in top_idx:
            results.append(f"[相关度 {scores[i]:.3f}] {self.chunks[i]}")
        return "\n\n---\n\n".join(results)
