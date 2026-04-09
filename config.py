import os

# ─── 路径配置 ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
STYLE_DIR  = os.path.join(BASE_DIR, "style_data")

for d in [UPLOAD_DIR, CHROMA_DIR, STYLE_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── 嵌入模型 ────────────────────────────────────────────────
# 支持中文的轻量多语言模型（~84MB），首次运行自动下载
EMBED_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# 如果网络慢，可设置国内镜像：
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ─── 分块参数 ────────────────────────────────────────────────
CHUNK_WINDOW_SIZE   = 10   # 滑动窗口大小（消息条数）
CHUNK_WINDOW_OVERLAP = 3   # 窗口重叠条数
ANCHOR_CONTEXT_SIZE  = 2   # anchor 模式前后各取几条上下文
SESSION_GAP_MINUTES  = 30  # 超过此分钟间隔则切割为新会话

# ─── RAG 检索参数 ────────────────────────────────────────────
RETRIEVAL_TOP_K = 10   # 向量检索初始数量
RERANK_TOP_K    = 5    # 重排后保留数量

# ─── 默认 LLM 配置（运行时可通过 /api/config 修改） ─────────
DEFAULT_LLM_CONFIG = {
    "base_url": "https://api.openai.com/v1",
    "api_key":  "sk-your-key-here",
    "model":    "gpt-4o-mini",
}

# ─── Flask ────────────────────────────────────────────────────
SECRET_KEY    = "wechat-skills-secret-2024"
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
