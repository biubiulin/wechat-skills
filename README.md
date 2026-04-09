# 微信技能蒸馏 —— 从聊天记录提炼 AI 分身

将微信聊天记录蒸馏为一个能以该人**知识 + 风格**回答问题的 RAG Web 应用。

## 快速开始

### 1. 安装依赖

```bash
pip install chromadb sentence-transformers openai jieba flask pandas
```

### 2. 启动应用

```bash
cd wechat-skills
python app.py
```

浏览器打开 http://localhost:7860

### 3. 使用流程

1. **上传聊天记录**：支持 `.txt` / `.csv` 格式
2. **选择目标人物**：从识别到的发言人中选择要蒸馏的对象
3. **配置 LLM 接口**：填写 API Key 和 Base URL（支持 OpenAI / DeepSeek / 智谱 / 通义等）
4. **开始蒸馏**：系统自动分析风格、向量化知识、生成专属 Prompt
5. **开始对话**：以微信风格界面与 AI 分身交流

## 支持的聊天记录格式

**TXT 格式**（各种导出工具的主流格式）：
```
2023-01-01 10:00:00 小明
你好，关于 Python 异步编程我研究过很久...

2023-01-01 10:01:00 小红
那你的思路是什么？
```

**CSV 格式**（自动识别列名）：
```csv
时间,发言人,内容
2023-01-01 10:00:00,小明,你好啊
```

## 推荐的微信导出工具

- **Windows**：[WeChatMsg](https://github.com/LC044/WeChatMsg) —— 支持导出 TXT/CSV
- **macOS**：[WechatExporter](https://github.com/BlueMatthew/WechatExporter)
- **通用**：微信 PC 版自带"备份与恢复"可导出文本

## 技术架构

```
上传文件 → 解析(TXT/CSV) → 清洗 → 分块(3种策略)
         → 向量化(MiniLM) → ChromaDB 存储
         → 风格分析(jieba) → System Prompt 生成
         
用户提问 → 向量检索 → 关键词重排 → Prompt 组装
         → OpenAI 兼容 LLM(流式) → 微信风格界面渲染
```

## 支持的 LLM 接口

| 服务 | Base URL | 推荐模型 |
|------|----------|---------|
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| 智谱 AI | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-flash` |
| 通义千问 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
| 本地 Ollama | `http://localhost:11434/v1` | `qwen2.5:7b` |

## 目录结构

```
wechat-skills/
├── app.py              # Flask 主应用
├── config.py           # 全局配置
├── pipeline/           # 数据处理流水线
│   ├── parser.py       # TXT/CSV 解析
│   ├── cleaner.py      # 数据清洗
│   ├── chunker.py      # 智能分块
│   ├── embedder.py     # 向量化
│   ├── style_analyzer.py   # 风格分析
│   └── prompt_builder.py   # Prompt 生成
├── store/
│   ├── chroma_store.py # ChromaDB 封装
│   └── session_store.py    # 会话状态
├── rag/
│   ├── retriever.py    # 语义检索+重排
│   └── generator.py    # LLM 调用(流式)
└── templates/          # 微信风格 Web 界面
```
