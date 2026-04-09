"""
app.py  —  Flask 主应用
"""
import os
import json
import threading
from flask import (
    Flask, request, jsonify, render_template,
    Response, stream_with_context, redirect, url_for
)
from config import UPLOAD_DIR, STYLE_DIR, SECRET_KEY, MAX_FILE_SIZE
from store import session_store

app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


# ─────────────────────────────────────────────────────
# 页面路由
# ─────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/setup/<sid>")
def setup(sid):
    sess = session_store.get(sid)
    if not sess:
        return redirect(url_for("index"))
    return render_template("setup.html", sid=sid, session=sess)


@app.route("/chat/<sid>")
def chat_page(sid):
    sess = session_store.get(sid)
    if not sess or sess.get("status") != "ready":
        return redirect(url_for("setup", sid=sid))
    return render_template("chat.html", sid=sid, session=sess)


# ─────────────────────────────────────────────────────
# API：上传文件
# ─────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "请选择文件"}), 400

    filename = f.filename or "chat.txt"
    file_bytes = f.read()

    from pipeline.parser import parse_file, get_speakers
    try:
        messages = parse_file(filename, file_bytes)
    except Exception as e:
        return jsonify({"error": f"解析失败：{e}"}), 400

    if not messages:
        return jsonify({"error": "未能从文件中解析到消息，请检查格式"}), 400

    speakers = get_speakers(messages)
    sid = session_store.new_session()

    # 保存原始文件
    save_path = os.path.join(UPLOAD_DIR, f"{sid}_{filename}")
    with open(save_path, "wb") as fp:
        fp.write(file_bytes)

    session_store.update(
        sid,
        messages=messages,
        speakers=speakers,
        filename=filename,
        file_path=save_path,
        preview=[{
            "timestamp": m.get("timestamp", ""),
            "speaker": m.get("speaker", ""),
            "content": m.get("content", "")[:80],
        } for m in messages[:10]],
    )

    return jsonify({
        "session_id": sid,
        "total_messages": len(messages),
        "speakers": speakers,
        "preview": session_store.get(sid)["preview"],
    })


# ─────────────────────────────────────────────────────
# API：触发后台处理
# ─────────────────────────────────────────────────────

@app.route("/api/process", methods=["POST"])
def api_process():
    data = request.json or {}
    sid = data.get("session_id")
    target = data.get("target_speaker")

    if not sid or not target:
        return jsonify({"error": "缺少参数"}), 400

    sess = session_store.get(sid)
    if not sess:
        return jsonify({"error": "会话不存在"}), 404

    # 保存 LLM 配置
    llm_cfg = data.get("llm_config", {})
    if llm_cfg:
        session_store.set_llm_config(**llm_cfg)

    session_store.update(sid, target=target, status="processing", progress=0)

    # 后台线程处理
    t = threading.Thread(target=_process_task, args=(sid, target), daemon=True)
    t.start()

    return jsonify({"ok": True, "message": "处理已开始"})


def _process_task(sid: str, target_speaker: str):
    """后台处理流水线"""
    try:
        sess = session_store.get(sid)
        messages = sess["messages"]

        # Step 1: 清洗
        session_store.set_progress(sid, 10, "processing")
        from pipeline.cleaner import clean_messages
        cleaned = clean_messages(messages)

        # Step 2: 分块
        session_store.set_progress(sid, 25)
        from pipeline.chunker import build_all_chunks
        chunks = build_all_chunks(cleaned, target_speaker)

        if not chunks:
            session_store.update(sid, status="error", error="目标发言人消息太少，无法处理")
            return

        # Step 3: 向量化
        session_store.set_progress(sid, 40)
        from pipeline.embedder import encode
        texts = [c["text"] for c in chunks]

        # 分批向量化，避免内存溢出
        batch_size = 64
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            all_embs.extend(encode(batch))
            progress = 40 + int((i / len(texts)) * 30)
            session_store.set_progress(sid, progress)

        # Step 4: 存入 ChromaDB
        session_store.set_progress(sid, 72)
        from store.chroma_store import delete_collection, add_chunks
        delete_collection(target_speaker)
        add_chunks(target_speaker, chunks, all_embs)

        # Step 5: 风格分析
        session_store.set_progress(sid, 85)
        from pipeline.style_analyzer import analyze, save_style
        style = analyze(cleaned, target_speaker)
        style_path = os.path.join(STYLE_DIR, f"{sid}_{target_speaker}.json")
        save_style(style, style_path)

        # Step 6: 生成 System Prompt
        session_store.set_progress(sid, 95)
        from pipeline.prompt_builder import build_system_prompt
        system_prompt = build_system_prompt(style)
        prompt_path = os.path.join(STYLE_DIR, f"{sid}_{target_speaker}_prompt.txt")
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(system_prompt)

        session_store.update(
            sid,
            status="ready",
            progress=100,
            style_path=style_path,
            prompt_path=prompt_path,
            style=style,
            chunk_count=len(chunks),
        )

    except Exception as e:
        import traceback
        session_store.update(sid, status="error", error=str(e), traceback=traceback.format_exc())


# ─────────────────────────────────────────────────────
# API：查询处理进度
# ─────────────────────────────────────────────────────

@app.route("/api/status/<sid>")
def api_status(sid):
    sess = session_store.get(sid)
    if not sess:
        return jsonify({"error": "会话不存在"}), 404
    return jsonify({
        "status":   sess.get("status"),
        "progress": sess.get("progress", 0),
        "error":    sess.get("error"),
        "chunk_count": sess.get("chunk_count", 0),
    })


# ─────────────────────────────────────────────────────
# API：配置 LLM
# ─────────────────────────────────────────────────────

@app.route("/api/config", methods=["POST"])
def api_config():
    data = request.json or {}
    session_store.set_llm_config(**{k: v for k, v in data.items() if v})
    return jsonify({"ok": True, "config": session_store.get_llm_config()})


@app.route("/api/config", methods=["GET"])
def api_get_config():
    cfg = session_store.get_llm_config()
    # 不返回完整 api_key
    safe = dict(cfg)
    if safe.get("api_key"):
        safe["api_key"] = safe["api_key"][:8] + "****"
    return jsonify(safe)


# ─────────────────────────────────────────────────────
# API：问答（普通 + 流式）
# ─────────────────────────────────────────────────────

@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json or {}
    sid = data.get("session_id")
    question = data.get("question", "").strip()

    if not sid or not question:
        return jsonify({"error": "缺少参数"}), 400

    sess = session_store.get(sid)
    if not sess or sess.get("status") != "ready":
        return jsonify({"error": "模型尚未准备好"}), 400

    target = sess["target"]
    prompt_path = sess.get("prompt_path")
    if not prompt_path or not os.path.exists(prompt_path):
        return jsonify({"error": "System Prompt 文件不存在"}), 500

    with open(prompt_path, "r", encoding="utf-8") as f:
        system_prompt_template = f.read()

    from rag.retriever import retrieve
    from rag.generator import chat as llm_chat

    chunks = retrieve(target, question)
    history = sess.get("chat_history", [])
    answer = llm_chat(system_prompt_template, chunks, question, history)

    session_store.append_chat(sid, "user", question)
    session_store.append_chat(sid, "assistant", answer)

    return jsonify({"answer": answer, "source_count": len(chunks)})


@app.route("/api/chat/stream")
def api_chat_stream():
    sid = request.args.get("session_id")
    question = request.args.get("question", "").strip()

    if not sid or not question:
        return Response("data: {\"error\": \"缺少参数\"}\n\n", mimetype="text/event-stream")

    sess = session_store.get(sid)
    if not sess or sess.get("status") != "ready":
        return Response("data: {\"error\": \"模型尚未准备好\"}\n\n", mimetype="text/event-stream")

    target = sess["target"]
    prompt_path = sess.get("prompt_path")
    if not prompt_path or not os.path.exists(prompt_path):
        return Response("data: {\"error\": \"Prompt 文件不存在\"}\n\n", mimetype="text/event-stream")

    with open(prompt_path, "r", encoding="utf-8") as f:
        system_prompt_template = f.read()

    from rag.retriever import retrieve
    from rag.generator import stream_chat

    chunks = retrieve(target, question)
    history = sess.get("chat_history", [])

    session_store.append_chat(sid, "user", question)
    full_answer = []

    def generate():
        for line in stream_chat(system_prompt_template, chunks, question, history):
            if line.startswith("data: ") and "[DONE]" not in line:
                try:
                    payload = json.loads(line[6:])
                    full_answer.append(payload.get("text", ""))
                except Exception:
                    pass
            yield line
        session_store.append_chat(sid, "assistant", "".join(full_answer))

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
