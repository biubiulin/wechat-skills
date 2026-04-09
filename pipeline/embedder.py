"""
embedder.py  —  向量化封装（sentence-transformers）
"""
from typing import List
from config import EMBED_MODEL_NAME

_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model


def encode(texts: List[str]) -> List[List[float]]:
    """批量将文本列表转换为向量"""
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return embeddings.tolist()


def encode_one(text: str) -> List[float]:
    """单条文本向量化"""
    return encode([text])[0]
