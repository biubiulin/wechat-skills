"""
session_store.py  —  内存会话状态管理
存储上传文件信息、处理进度、LLM 配置等
"""
import uuid
import threading
from typing import Dict, Any, Optional

_lock = threading.Lock()
_sessions: Dict[str, Dict[str, Any]] = {}

# 全局 LLM 配置（运行时可修改）
_llm_config: Dict[str, str] = {
    "base_url": "https://api.openai.com/v1",
    "api_key":  "sk-your-key-here",
    "model":    "gpt-4o-mini",
}


def new_session() -> str:
    sid = str(uuid.uuid4())[:8]
    with _lock:
        _sessions[sid] = {
            "status":    "uploaded",   # uploaded / processing / ready / error
            "progress":  0,
            "messages":  [],
            "speakers":  [],
            "target":    None,
            "style_path": None,
            "error":     None,
            "chat_history": [],
        }
    return sid


def get(sid: str) -> Optional[Dict]:
    return _sessions.get(sid)


def update(sid: str, **kwargs):
    with _lock:
        if sid in _sessions:
            _sessions[sid].update(kwargs)


def set_progress(sid: str, progress: int, status: str = None):
    with _lock:
        if sid in _sessions:
            _sessions[sid]["progress"] = progress
            if status:
                _sessions[sid]["status"] = status


def append_chat(sid: str, role: str, content: str):
    with _lock:
        if sid in _sessions:
            _sessions[sid]["chat_history"].append({
                "role": role,
                "content": content
            })


def get_llm_config() -> Dict[str, str]:
    return dict(_llm_config)


def set_llm_config(**kwargs):
    with _lock:
        _llm_config.update(kwargs)
