# 🤖 LangGraph 个人助理 Agent

> 基于 LangGraph 实现的对话智能体，集成 **RAG 检索**、**多工具自主规划**、**多轮记忆**与**流式输出**。

一个图，三个工具，四条亮点——模型自己决定调什么工具、按什么顺序、记不记得上一轮。

---

## 架构

```
START
  │
  ▼
┌─────────┐   有 tool_calls   ┌─────────┐
│ chatbot  │ ───────────────→ │  tools  │
│ (LLM)   │                   │(执行工具)│
└─────────┘                   └─────────┘
  ▲    │                           │
  │    │         没有 tool_calls    │
  │    └──────────→ END            │
  │                                │
  └────────── 回头边 ──────────────┘
           (ReAct 循环)
```

模型看完整对话 → 决定直接回答还是调工具 → 工具结果送回模型 → 模型再判断 → 循环直到不需要工具为止。

---

## 四个亮点

### 1. 多工具自主规划（ReAct）

三个工具挂在同一个图上，模型自己决定调哪个、调几次：

- `multiply(a, b)` — 计算
- `get_weather(city)` — 天气查询
- `search_products(query)` — RAG 商品检索

问"北京几度？乘以4？"，模型会自动：`get_weather(北京)` → 拿到 25 → `multiply(25, 4)` → 100 → 用人话回答。**两轮工具调用，模型自己排的顺序。**

### 2. RAG 中文商品检索

- 嵌入模型：`text-embedding-3-small`（OpenAI API，多语言，支持中文）
- 向量库：Chroma，现场从 15 条中文商品语料建库
- 模型判断用户问的是商品相关问题时，自动调 `search_products` 做相似度检索，把结果塞进回复

```
你: 牛奶和面包推荐？
  🔧 search_products({'query': '牛奶'})
  🔧 search_products({'query': '面包'})
  🤖 找到以下商品：有机全脂牛奶 1L ¥12.8、全麦吐司面包 ¥9.9 ...
```

### 3. 多轮记忆（MemorySaver）

同一个 `thread_id` = 同一段对话记忆。三个齿轮缺一不可：

| 齿轮 | 作用 | 代码 |
|------|------|------|
| `checkpointer=MemorySaver()` | 图把每轮 state 存下来 | `compile(checkpointer=MemorySaver())` |
| `thread_id` | 决定记的是哪段对话 | `{"configurable": {"thread_id": "demo"}}` |
| 整段 messages 喂进 invoke | 模型看得见历史 | `llm.invoke(state["messages"])` |

验证：第一轮算出 100，第二轮说"把刚才结果再乘2"（不报数字）→ 模型记起 100 → 算出 200。

### 4. 流式输出

`graph.stream(stream_mode="updates")` 按节点粒度输出每一步动作，能看到模型的中间推理过程（调了什么工具、传了什么参数），而不是只看到最终回答。

---

## 技术栈

| 组件 | 选型 |
|------|------|
| Agent 框架 | LangGraph 0.4.7 |
| LLM | GPT-4o（via OpenAI 兼容中转） |
| 嵌入模型 | text-embedding-3-small（OpenAI API） |
| 向量库 | Chroma（本地落盘） |
| 对话记忆 | MemorySaver（内存 checkpointer） |
| 工具注册 | LangChain `@tool` 装饰器 |

---

## 运行方式

```bash
# 1. 进入项目目录
cd /d/langgraph-练习

# 2. 配置 .env（已含 key 和中转地址，无需改）
#    OPENAI_API_KEY=sk-xxx
#    OPENAI_API_BASE=https://ai.comfly.org/v1

# 3. 运行（借零售项目的 venv，全局没装 langgraph）
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 \
"/d/LongGraph零售助手/LangGraph-Retail-Assistant/venv/Scripts/python.exe" personal_assistant.py
```

> 中转站 `ai.comfly.org` 直连可用，不用挂代理。
> Embedding 和 Chat 可能需要不同权限的 key，报 403 时检查 `.env`。

---

## 运行输出示例

```
你: 北京今天多少度？把这个温度乘以 4 是多少？
  🔧 get_weather({'city': '北京'})
  🔧 multiply({'a': 25, 'b': 4})
  🤖 北京今天 25°C，乘以 4 等于 100。

你: 我想买点早餐，有没有牛奶和面包推荐？
  🔧 search_products({'query': '牛奶'})
  🔧 search_products({'query': '面包'})
  🤖 为您推荐：有机全脂牛奶 1L ¥12.8；全麦吐司面包 ¥9.9。

你: 把刚才北京温度算出的那个结果再乘以 2。
  🔧 multiply({'a': 100, 'b': 2})
  🤖 刚才算出的 100 乘以 2 等于 200。

✅ 一个图同时跑通：多工具规划 + RAG + 多轮记忆
```

---

## 踩过的坑

| 坑 | 现象 | 解法 |
|----|------|------|
| 中转站 key 按模型分权限 | embedding 报 403 "无权访问模型" | chat 和 embedding 用不同 key，换有权限的 key |
| Chroma 纯内存模式 bug | `RustBindingsAPI has no attribute bindings` | 必须给 `persist_directory` 落盘，不能省 |
| 本地 HuggingFace 嵌入极慢 | `all-MiniLM-L6-v2` CPU 加载卡住 | 改走 OpenAI embedding API，几秒搞定 |
| 嵌入模型维度不匹配 | build 和 query 用不同模型，检索全废 | 统一用同一个模型，本项目全链路 `text-embedding-3-small` |
| 文件锁 vector_db | python 进程被杀不释放句柄 | `Get-Process python | Stop-Process -Force` 后再删重建 |

---

## 文件清单

```
langgraph-练习/
├── personal_assistant.py   ← 简历项目（本 README 对应的主文件）
├── mood.py                 ← 语义路由 + 结构化输出 + 多轮记忆
├── tool_demo.py            ← 纯 ReAct 工具调用
├── tool_memory.py          ← 工具 + 记忆合体
├── multi_tool.py           ← 多工具自主规划
├── stream_demo.py          ← 流式输出对比
├── chat_cli.py             ← 命令行交互机器人
├── 学习总结.md              ← 五节速查文档
├── 求职冲刺接力流程.md      ← 面试准备路线
└── .env                    ← API key（已 gitignore）
```

---

## 一句话简历

> 基于 LangGraph 实现集成 RAG 检索、多工具调用(ReAct)与多轮记忆的个人助理 Agent。
