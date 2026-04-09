"""
style_analyzer.py  —  分析目标人的说话风格
输出 dict 供 prompt_builder 使用
"""
import re
import json
from collections import Counter
from typing import List, Dict


# ─── 常用停用词（简化版） ────────────────────────────────────
_STOPWORDS = set([
    "的", "了", "是", "我", "你", "他", "她", "它", "我们", "你们", "他们",
    "在", "有", "和", "就", "都", "也", "这", "那", "不", "一", "个",
    "说", "吗", "啊", "哦", "嗯", "呢", "吧", "哈", "哇", "哈哈",
    "什么", "怎么", "为什么", "因为", "所以", "但是", "然后", "如果",
    "一个", "一些", "可以", "可能", "应该", "觉得", "感觉",
])

# 语气词
_TONE_WORDS = ["啊", "哦", "嗯", "呢", "吧", "哈", "哈哈", "哈哈哈", "嘿", "哎", "唉", "哇", "嘛", "咯"]

# 常用开头词
_OPENER_WORDS = [
    "我觉得", "其实", "你看", "说实话", "说真的", "不过", "但是",
    "然后", "所以", "因为", "而且", "另外", "对了", "顺便",
    "我认为", "感觉", "主要是", "关键是", "重点是",
]


def _simple_tokenize(text: str) -> List[str]:
    """使用 jieba 分词，降级到简单正则"""
    try:
        import jieba
        return [w for w in jieba.cut(text) if len(w.strip()) >= 2 and w.strip() not in _STOPWORDS]
    except ImportError:
        # 降级：提取长度>=2的中文词组
        tokens = re.findall(r'[\u4e00-\u9fff]{2,6}', text)
        return [t for t in tokens if t not in _STOPWORDS]


def _extract_ngrams(messages: List[str], n: int = 2) -> Counter:
    """提取 n-gram 口头禅"""
    cnt = Counter()
    for msg in messages:
        # 只处理中文部分
        text = re.sub(r'[^\u4e00-\u9fff]', '', msg)
        for i in range(len(text) - n + 1):
            gram = text[i:i+n]
            cnt[gram] += 1
    return cnt


def analyze(messages: List[Dict], target_speaker: str) -> Dict:
    """
    分析目标人说话风格
    返回包含风格特征的 dict
    """
    target_msgs = [m["content"] for m in messages if m.get("speaker") == target_speaker]

    if not target_msgs:
        return {}

    # ── 1. 词汇特征 ──────────────────────────────────────────
    all_tokens = []
    for msg in target_msgs:
        all_tokens.extend(_simple_tokenize(msg))
    word_freq = Counter(all_tokens)
    top_words = [w for w, _ in word_freq.most_common(30)]

    # ── 2. 口头禅（2~4 gram 高频片段） ───────────────────────
    catchphrases = []
    for n in (2, 3, 4):
        grams = _extract_ngrams(target_msgs, n)
        # 过滤出现 3 次以上的
        for gram, cnt in grams.most_common(5):
            if cnt >= 3 and gram not in _STOPWORDS:
                catchphrases.append(gram)

    # ── 3. 句式特征 ──────────────────────────────────────────
    lengths = [len(msg) for msg in target_msgs]
    avg_len = round(sum(lengths) / len(lengths), 1) if lengths else 0

    opener_cnt = Counter()
    for msg in target_msgs:
        for op in _OPENER_WORDS:
            if msg.startswith(op):
                opener_cnt[op] += 1
    top_openers = [w for w, _ in opener_cnt.most_common(5)]

    # ── 4. 语气词统计 ─────────────────────────────────────────
    tone_cnt = Counter()
    for msg in target_msgs:
        for tw in _TONE_WORDS:
            tone_cnt[tw] += msg.count(tw)
    top_tones = [w for w, _ in tone_cnt.most_common(5) if tone_cnt[w] > 0]

    # ── 5. 表情和标点习惯 ─────────────────────────────────────
    # Emoji 检测（简单范围）
    emoji_pat = re.compile(
        "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF\U0001F700-\U0001F77F"
        "\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF\U00002702-\U000027B0]+",
        re.UNICODE
    )
    emoji_msgs = sum(1 for m in target_msgs if emoji_pat.search(m))
    emoji_rate = round(emoji_msgs / len(target_msgs), 2) if target_msgs else 0

    # 感叹号、省略号习惯
    exclaim_cnt = sum(m.count("！") + m.count("!") for m in target_msgs)
    ellipsis_cnt = sum(m.count("...") + m.count("……") for m in target_msgs)

    # ── 6. 领域关键词（词频过滤停用词后 top20） ───────────────
    domain_keywords = [w for w, _ in word_freq.most_common(50)
                       if len(w) >= 2 and w not in _STOPWORDS][:20]

    result = {
        "target_speaker": target_speaker,
        "message_count":  len(target_msgs),
        "avg_msg_length": avg_len,
        "top_words":      top_words[:20],
        "catchphrases":   list(dict.fromkeys(catchphrases))[:10],  # 去重保序
        "top_openers":    top_openers,
        "tone_words":     top_tones,
        "emoji_rate":     emoji_rate,
        "exclaim_count":  exclaim_cnt,
        "ellipsis_count": ellipsis_cnt,
        "domain_keywords": domain_keywords,
    }
    return result


def save_style(style_dict: Dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(style_dict, f, ensure_ascii=False, indent=2)


def load_style(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
