"""
chroma_store.py  —  ChromaDB 封装
每个目标人物对应一个独立的 Collection
"""
import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from config import CHROMA_DIR


_client = None


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
    return _client


def _collection_name(speaker: str) -> str:
    """将发言人名字转换为合法 collection 名"""
    import re
    name = re.sub(r'[^\w\u4e00-\u9fff]', '_', speaker)
    return f"speaker_{name}"[:63]


def get_or_create_collection(speaker: str):
    client = get_client()
    name = _collection_name(speaker)
    return client.get_or_create_collection(
        name=name,
        metadata={"speaker": speaker}
    )


def delete_collection(speaker: str):
    client = get_client()
    name = _collection_name(speaker)
    try:
        client.delete_collection(name)
    except Exception:
        pass


def list_speakers() -> List[str]:
    """列出所有已处理的发言人"""
    client = get_client()
    collections = client.list_collections()
    speakers = []
    for col in collections:
        meta = col.metadata or {}
        sp = meta.get("speaker", col.name.replace("speaker_", ""))
        speakers.append(sp)
    return speakers


def add_chunks(speaker: str, chunks: List[Dict], embeddings: List[List[float]]):
    """批量添加文本块到向量库"""
    col = get_or_create_collection(speaker)

    ids = []
    docs = []
    metas = []
    embs = []

    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        chunk_id = f"{_collection_name(speaker)}_{i}"
        ids.append(chunk_id)
        docs.append(chunk["text"])
        metas.append({
            "speaker":    chunk.get("speaker", speaker),
            "timestamp":  chunk.get("timestamp", ""),
            "chunk_type": chunk.get("chunk_type", ""),
        })
        embs.append(emb)

    # 分批插入（ChromaDB 单次最多 5000）
    batch_size = 500
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        col.add(
            ids=ids[start:end],
            documents=docs[start:end],
            metadatas=metas[start:end],
            embeddings=embs[start:end],
        )


def query(speaker: str, query_embedding: List[float], top_k: int = 10) -> List[Dict]:
    """语义检索，返回 top_k 结果"""
    col = get_or_create_collection(speaker)
    results = col.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"]
    )
    if not results or not results["documents"]:
        return []

    items = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        items.append({
            "text":      doc,
            "metadata":  meta,
            "score":     1 - dist,  # 转换为相似度
        })
    return items


def collection_count(speaker: str) -> int:
    col = get_or_create_collection(speaker)
    return col.count()
