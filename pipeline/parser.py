"""
parser.py  —  解析微信聊天记录（TXT / CSV）
统一输出格式：List[dict]  每条 = {timestamp: str, speaker: str, content: str}
"""
import re
import io
from datetime import datetime
from typing import List, Dict

import pandas as pd

# ──────────────────────────────────────────────────
# TXT 格式：多种常见导出模式
# ──────────────────────────────────────────────────
_TXT_PATTERNS = [
    # "2023-01-01 10:00:00 小明" 或 "2023/01/01 10:00:00 小明"
    re.compile(r'^(\d{4}[-/]\d{2}[-/]\d{2}\s+\d{2}:\d{2}(?::\d{2})?)\s+(.+)$'),
    # "小明 10:00:00"（无日期，较少见）
    re.compile(r'^(.+?)\s+(\d{2}:\d{2}(?::\d{2})?)$'),
]

# 需要跳过的系统行标志
_SYSTEM_KEYWORDS = ["以下为系统消息", "—————", "消息记录", "聊天记录"]


def _is_system_line(line: str) -> bool:
    return any(kw in line for kw in _SYSTEM_KEYWORDS)


def parse_txt(text: str) -> List[Dict]:
    """解析 TXT 格式聊天记录"""
    messages = []
    current = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or _is_system_line(line):
            continue

        matched = False
        for pattern in _TXT_PATTERNS:
            m = pattern.match(line)
            if m:
                # 保存上一条
                if current and current.get("content", "").strip():
                    messages.append(current)
                # 模式 1：时间戳 + 发言人
                if len(m.groups()) == 2:
                    g1, g2 = m.group(1).strip(), m.group(2).strip()
                    # 判断 g1 是时间还是发言人
                    if re.match(r'\d{4}', g1):
                        current = {"timestamp": g1, "speaker": g2, "content": ""}
                    else:
                        current = {"timestamp": g2, "speaker": g1, "content": ""}
                matched = True
                break

        if not matched and current is not None:
            # 续行：追加内容
            current["content"] = (current["content"] + "\n" + line).strip()

    if current and current.get("content", "").strip():
        messages.append(current)

    return messages


def _guess_csv_columns(df: pd.DataFrame):
    """模糊匹配列名，返回 (time_col, speaker_col, content_col) 或 None"""
    time_kws    = ["time", "时间", "timestamp", "date", "日期", "sendtime"]
    speaker_kws = ["name", "发言人", "speaker", "user", "用户", "from", "nickname", "昵称", "talker"]
    content_kws = ["content", "内容", "消息", "message", "text", "msg", "body"]

    cols_lower = {c.lower(): c for c in df.columns}

    def find_col(kws):
        for kw in kws:
            if kw in cols_lower:
                return cols_lower[kw]
        # 模糊包含匹配
        for kw in kws:
            for col_l, col in cols_lower.items():
                if kw in col_l:
                    return col
        return None

    tc = find_col(time_kws)
    sc = find_col(speaker_kws)
    cc = find_col(content_kws)
    return tc, sc, cc


def parse_csv(file_bytes: bytes, encoding: str = "utf-8") -> List[Dict]:
    """解析 CSV 格式聊天记录"""
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(file_bytes), encoding="gbk")

    tc, sc, cc = _guess_csv_columns(df)
    if not cc:
        raise ValueError(f"无法识别内容列，当前列名：{list(df.columns)}")

    messages = []
    for _, row in df.iterrows():
        content = str(row[cc]).strip() if cc else ""
        if not content or content.lower() in ("nan", "none", ""):
            continue
        messages.append({
            "timestamp": str(row[tc]).strip() if tc else "",
            "speaker":   str(row[sc]).strip() if sc else "未知",
            "content":   content,
        })
    return messages


def parse_file(filename: str, file_bytes: bytes) -> List[Dict]:
    """根据文件名后缀自动选择解析方式"""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        return parse_csv(file_bytes)
    else:
        # 尝试 utf-8 / gbk
        for enc in ("utf-8", "gbk", "utf-8-sig"):
            try:
                text = file_bytes.decode(enc)
                result = parse_txt(text)
                if result:
                    return result
            except Exception:
                continue
        return []


def get_speakers(messages: List[Dict]) -> List[str]:
    """获取所有发言人（按发言次数降序）"""
    from collections import Counter
    cnt = Counter(m["speaker"] for m in messages)
    return [sp for sp, _ in cnt.most_common()]
