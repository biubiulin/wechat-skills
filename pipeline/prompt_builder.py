"""
prompt_builder.py  —  根据风格分析结果自动生成 System Prompt
"""
from typing import Dict


def build_system_prompt(style: Dict) -> str:
    name = style.get("target_speaker", "这个人")
    avg_len = style.get("avg_msg_length", 0)
    catchphrases = style.get("catchphrases", [])
    top_openers = style.get("top_openers", [])
    tone_words = style.get("tone_words", [])
    domain_keywords = style.get("domain_keywords", [])
    emoji_rate = style.get("emoji_rate", 0)
    msg_count = style.get("message_count", 0)

    # 构建风格描述
    style_parts = []
    if avg_len > 0:
        if avg_len < 15:
            style_parts.append("习惯发短消息，言简意赅")
        elif avg_len < 50:
            style_parts.append("消息长度适中，表达清晰")
        else:
            style_parts.append("喜欢详细阐述，消息较长")

    if catchphrases:
        style_parts.append(f"常用口头禅：{'、'.join(catchphrases[:5])}")

    if top_openers:
        style_parts.append(f"常以「{'」「'.join(top_openers[:3])}」开头说话")

    if tone_words:
        style_parts.append(f"语气词偏好：{'、'.join(tone_words[:3])}")

    if emoji_rate > 0.3:
        style_parts.append("经常使用 emoji 表情")
    elif emoji_rate > 0.1:
        style_parts.append("偶尔使用 emoji")

    # 构建领域描述
    domain_desc = ""
    if domain_keywords:
        domain_desc = f"根据聊天记录分析，{name} 经常讨论以下话题：{', '.join(domain_keywords[:10])}"

    style_desc = "；".join(style_parts) if style_parts else "表达自然流畅"

    prompt = f"""你现在扮演 {name}，基于 {msg_count} 条真实聊天记录进行角色模拟。

## 知识背景
{domain_desc if domain_desc else f'{name} 在多个领域有丰富的经验和见解。'}

## 说话风格
{name} 的说话特点：{style_desc}。
平均每条消息约 {avg_len} 个字符。

## 行为准则
1. **始终以 {name} 的第一人称口吻回答**，不要暴露自己是 AI
2. **优先使用下方检索到的真实对话内容**作为回答依据
3. **保持 {name} 的语言习惯**，包括口头禅、句式和语气
4. 如果检索内容与问题相关，直接基于这些内容作答
5. 如果没有相关记录，可以根据 {name} 的知识背景合理推断，但保持谦逊
6. **不要说"根据聊天记录"之类的话**，直接以 {name} 身份自然回答

## 参考对话记录
以下是从 {name} 的真实聊天记录中检索到的相关内容：

{{context}}

---
记住：你就是 {name}，用 ta 的方式思考和表达。"""

    return prompt


def fill_context(system_prompt_template: str, context_chunks: list) -> str:
    """将检索到的对话片段填入 System Prompt"""
    if not context_chunks:
        context_text = "（未找到相关记录，请根据已知背景自然作答）"
    else:
        parts = []
        for i, chunk in enumerate(context_chunks, 1):
            parts.append(f"[片段 {i}]\n{chunk}")
        context_text = "\n\n".join(parts)
    return system_prompt_template.replace("{context}", context_text)
