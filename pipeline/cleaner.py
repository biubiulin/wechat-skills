"""
cleaner.py  —  过滤无效消息，清洗内容
"""
import re
from typing import List, Dict

# 需要过滤掉的消息内容模式
_NOISE_PATTERNS = [
    re.compile(r'^\[图片\]$'),
    re.compile(r'^\[语音\]$'),
    re.compile(r'^\[视频\]$'),
    re.compile(r'^\[文件\]$'),
    re.compile(r'^\[链接\]$'),
    re.compile(r'^\[表情\]$'),
    re.compile(r'^\[动画表情\]$'),
    re.compile(r'^\[红包\]$'),
    re.compile(r'^\[转账\]$'),
    re.compile(r'.*撤回了一条消息.*'),
    re.compile(r'.*以下为系统消息.*'),
    re.compile(r'.*邀请.*加入群聊.*'),
    re.compile(r'.*修改了群名称.*'),
    re.compile(r'^/{1,2}[\w]+$'),   # 纯表情符号 /微笑
]

# 最短有效消息长度
MIN_CONTENT_LEN = 2


def _is_noise(content: str) -> bool:
    content = content.strip()
    if len(content) < MIN_CONTENT_LEN:
        return True
    for pat in _NOISE_PATTERNS:
        if pat.match(content):
            return True
    return False


def clean_messages(messages: List[Dict]) -> List[Dict]:
    """过滤噪音消息，清洗内容"""
    cleaned = []
    for msg in messages:
        content = msg.get("content", "").strip()
        if _is_noise(content):
            continue
        # 去除多余空白行
        content = re.sub(r'\n{3,}', '\n\n', content)
        cleaned.append({**msg, "content": content})
    return cleaned


def filter_by_speaker(messages: List[Dict], target_speaker: str) -> List[Dict]:
    """只保留目标发言人的消息"""
    return [m for m in messages if m.get("speaker") == target_speaker]
