"""
retriever.py  —  检索模块
向量语义检索 + 关键词重排
"""
import re
from typing import List, Dict
from config import RETRIEVAL_TOP_K, RERANK_TOP_K


def _keyword_score(text: str, query: str) -> float:
    """简单关键词匹配得分（BM-like TF）"""
    query_tokens = re.findall(r'[\u4e00-\u9fff]{1,}|\w+', query.lower())
    text_lower = text.lower()
    score = 0.0
    for token in query_tokens:
        if len(token) >= 2:
            count = text_lower.count(token)
            score += count * (1.0 / (1.0 + count))  # 饱和函数
    return score


def retrieve(speaker: str, query_text: str, top_k: int = RERANK_TOP_K) -> List[str]:
    """
    检索与 query_text 最相关的对话片段
    返回文本列表（已排序）
    """
    from pipeline.embedder import encode_one
    from store.chroma_store import query as chroma_query

    # 1. 向量检索
    q_emb = encode_one(query_text)
    candidates = chroma_query(speaker, q_emb, top_k=RETRIEVAL_TOP_K)

    if not candidates:
        return []

    # 2. 关键词重排：综合语义得分 + 关键词得分
    for item in candidates:
        kw_score = _keyword_score(item["text"], query_text)
        item["final_score"] = item["score"] * 0.7 + kw_score * 0.3

    candidates.sort(key=lambda x: x["final_score"], reverse=True)

    # 3. 去重（相似文本只保留最高分）
    seen_hashes = set()
    unique = []
    for item in candidates:
        # 取前 50 字符作为指纹
        fingerprint = item["text"][:50]
        if fingerprint not in seen_hashes:
            seen_hashes.add(fingerprint)
            unique.append(item)
        if len(unique) >= top_k:
            break

    return [item["text"] for item in unique]
