"""
chunker.py  —  将消息列表切分为适合向量检索的文本块
"""
from datetime import datetime
from typing import List, Dict
from config import (
    CHUNK_WINDOW_SIZE, CHUNK_WINDOW_OVERLAP,
    ANCHOR_CONTEXT_SIZE, SESSION_GAP_MINUTES
)


def _fmt_msg(msg: Dict) -> str:
    ts = msg.get("timestamp", "")
    sp = msg.get("speaker", "")
    ct = msg.get("content", "")
    return f"[{ts}] {sp}: {ct}" if ts else f"{sp}: {ct}"


def anchor_chunks(messages: List[Dict], target_speaker: str) -> List[Dict]:
    """
    以目标人发言为锚，包含前后 ANCHOR_CONTEXT_SIZE 条上下文。
    最适合捕捉"此人如何回答问题"的语境。
    """
    chunks = []
    n = len(messages)
    ctx = ANCHOR_CONTEXT_SIZE

    for i, msg in enumerate(messages):
        if msg.get("speaker") != target_speaker:
            continue
        start = max(0, i - ctx)
        end   = min(n, i + ctx + 1)
        window = messages[start:end]
        text = "\n".join(_fmt_msg(m) for m in window)
        chunks.append({
            "text":        text,
            "chunk_type":  "anchor",
            "speaker":     target_speaker,
            "timestamp":   msg.get("timestamp", ""),
            "anchor_msg":  msg.get("content", ""),
        })
    return chunks


def sliding_window_chunks(messages: List[Dict]) -> List[Dict]:
    """
    滑动窗口分块，适合知识检索。
    """
    chunks = []
    n = len(messages)
    step = CHUNK_WINDOW_SIZE - CHUNK_WINDOW_OVERLAP

    for start in range(0, n, step):
        end = min(n, start + CHUNK_WINDOW_SIZE)
        window = messages[start:end]
        if not window:
            break
        text = "\n".join(_fmt_msg(m) for m in window)
        chunks.append({
            "text":       text,
            "chunk_type": "sliding",
            "timestamp":  window[0].get("timestamp", ""),
            "speaker":    "",
        })
        if end == n:
            break
    return chunks


def _parse_time(ts: str):
    """尝试解析时间字符串，失败返回 None"""
    fmts = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(ts.strip(), fmt)
        except Exception:
            continue
    return None


def session_chunks(messages: List[Dict]) -> List[Dict]:
    """
    按时间会话切割（超过 SESSION_GAP_MINUTES 分钟间隔则切割）。
    适合主题聚类分析。
    """
    if not messages:
        return []

    chunks = []
    session = [messages[0]]

    for prev, curr in zip(messages, messages[1:]):
        t1 = _parse_time(prev.get("timestamp", ""))
        t2 = _parse_time(curr.get("timestamp", ""))
        gap_ok = False
        if t1 and t2:
            diff = (t2 - t1).total_seconds() / 60
            gap_ok = diff > SESSION_GAP_MINUTES
        if gap_ok:
            text = "\n".join(_fmt_msg(m) for m in session)
            chunks.append({
                "text":       text,
                "chunk_type": "session",
                "timestamp":  session[0].get("timestamp", ""),
                "speaker":    "",
            })
            session = [curr]
        else:
            session.append(curr)

    if session:
        text = "\n".join(_fmt_msg(m) for m in session)
        chunks.append({
            "text":       text,
            "chunk_type": "session",
            "timestamp":  session[0].get("timestamp", ""),
            "speaker":    "",
        })
    return chunks


def build_all_chunks(messages: List[Dict], target_speaker: str) -> List[Dict]:
    """合并三种分块策略，去重"""
    all_chunks = []
    all_chunks.extend(anchor_chunks(messages, target_speaker))
    all_chunks.extend(sliding_window_chunks(messages))
    all_chunks.extend(session_chunks(messages))

    # 简单去重（按 text 哈希）
    seen = set()
    unique = []
    for c in all_chunks:
        key = hash(c["text"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique
