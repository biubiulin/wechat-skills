"""
generator.py  —  组装 Prompt + 调用 LLM
支持普通返回和流式 SSE 输出
"""
import json
from typing import List, Dict, Generator, Optional
from store import session_store
from pipeline.prompt_builder import fill_context


def _get_client():
    """获取 OpenAI 兼容客户端"""
    from openai import OpenAI
    cfg = session_store.get_llm_config()
    return OpenAI(
        base_url=cfg.get("base_url", "https://api.openai.com/v1"),
        api_key=cfg.get("api_key", "sk-placeholder"),
    )


def chat(
    system_prompt_template: str,
    context_chunks: List[str],
    question: str,
    history: List[Dict] = None,
) -> str:
    """普通（非流式）问答，返回完整回答字符串"""
    system_prompt = fill_context(system_prompt_template, context_chunks)
    cfg = session_store.get_llm_config()
    model = cfg.get("model", "gpt-4o-mini")

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history[-10:])  # 保留最近 10 轮
    messages.append({"role": "user", "content": question})

    try:
        client = _get_client()
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        # 降级：返回最相关的原始片段
        if context_chunks:
            return f"（LLM 不可用，以下为相关原始记录）\n\n{context_chunks[0]}"
        return f"抱歉，暂时无法回答（{e}）"


def stream_chat(
    system_prompt_template: str,
    context_chunks: List[str],
    question: str,
    history: List[Dict] = None,
) -> Generator[str, None, None]:
    """流式问答，生成 SSE data 行"""
    system_prompt = fill_context(system_prompt_template, context_chunks)
    cfg = session_store.get_llm_config()
    model = cfg.get("model", "gpt-4o-mini")

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history[-10:])
    messages.append({"role": "user", "content": question})

    try:
        client = _get_client()
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield f"data: {json.dumps({'text': delta.content}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as e:
        # 降级
        fallback = context_chunks[0] if context_chunks else f"LLM 不可用：{e}"
        yield f"data: {json.dumps({'text': fallback}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
