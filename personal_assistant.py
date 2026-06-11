"""
个人助理 Agent —— 简历项目
================================================
把练过的零件拼成一个完整体，一个图串起来：
  ① ReAct 多工具自主规划（计算 / 天气 / 商品检索）
  ② RAG 向量检索（OpenAI embedding API，中文商品库，现场内存建库）
  ③ 多轮记忆（MemorySaver + thread_id）
  ④ 流式输出（stream_mode="updates" 看每一步）

简历句：基于 LangGraph 实现集成 RAG 检索、多工具调用(ReAct)
        与多轮记忆的个人助理 Agent。
"""
from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════
# RAG 准备：走中转站的 OpenAI embedding API（多语言，支持中文）
# 不下本地模型、不读磁盘库——现场拿中文商品语料建内存向量库(Chroma)。
# 不给 persist_directory = 纯内存，每次跑现建，几秒搞定，也省得管文件锁。
# ══════════════════════════════════════════════════════════
PRODUCTS = [
    "有机全脂牛奶 1L —— 牧场直供，无添加，每盒 ¥12.8",
    "低脂酸奶 200g×4 —— 益生菌发酵，控糖人群首选，¥15.9",
    "燕麦奶 1L —— 植物基，乳糖不耐受可喝，¥19.9",
    "新鲜鸡蛋 30枚 —— 农场散养，¥29.9",
    "全麦吐司面包 —— 高纤维，无蔗糖，¥9.9",
    "进口蓝莓 125g —— 智利空运，富含花青素，¥18.8",
    "有机菠菜 300g —— 当日采摘，¥6.9",
    "现磨咖啡豆 250g —— 中度烘焙，阿拉比卡，¥45",
    "特级初榨橄榄油 500ml —— 西班牙进口，¥58",
    "三文鱼刺身 200g —— 挪威进口，冷链直达，¥48",
    "鸡胸肉 500g —— 低脂高蛋白，健身首选，¥22.9",
    "糙米 2kg —— 粗粮主食，升糖慢，¥25.9",
    "无糖豆浆 1L —— 非转基因黄豆，¥13.9",
    "黑巧克力 70% 100g —— 低糖，¥16.9",
    "矿泉水 550ml×24 —— 天然弱碱性，¥36",
]

_vector_store = None


def get_vector_store():
    """单例：第一次用时把中文商品语料嵌入并建内存向量库，之后复用。"""
    global _vector_store
    if _vector_store is None:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        docs = [Document(page_content=p) for p in PRODUCTS]
        # 给独立临时目录（不碰零售项目的库）。纯内存模式新版 chroma 有 bug，故落盘。
        _vector_store = Chroma.from_documents(
            docs, embeddings, persist_directory="./pa_vecdb"
        )
    return _vector_store


# ══════════════════════════════════════════════════════════
# 三个工具：@tool 装饰器登记，docstring 是模型选工具的唯一依据
# ══════════════════════════════════════════════════════════

@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数相乘的结果。参数 a 和 b 是相乘的两个整数。"""
    return a * b


@tool
def get_weather(city: str) -> str:
    """查询某个城市今天的天气，返回温度和天气状况。参数 city 是城市名。"""
    return f"{city}今天晴，25摄氏度。"


@tool
def search_products(query: str) -> str:
    """在商品目录里检索相关商品。用于回答"有没有某类商品""推荐相关产品"
    这类问题。参数 query 是商品检索词（中文即可）。"""
    store = get_vector_store()
    results = store.similarity_search(query, k=3)
    if not results:
        return "没有找到相关商品。"
    lines = [f"- {doc.page_content}" for doc in results]
    return "找到以下商品：\n" + "\n".join(lines)


# ══════════════════════════════════════════════════════════
# 组图：START → chatbot →(有工具)→ tools → 回 chatbot →(没工具)→ END
# 和 multi_tool.py 完全同构，只是工具多了一个 RAG 检索
# ══════════════════════════════════════════════════════════
tools = [multiply, get_weather, search_products]
llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm_with_tools = llm.bind_tools(tools)


class State(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")        # 回头边 = ReAct 循环

graph = builder.compile(checkpointer=MemorySaver())   # 多轮记忆


def run(question, config):
    """跑一轮，流式打印每个节点的动作。"""
    print(f"\n你: {question}")
    for event in graph.stream({"messages": [question]}, config,
                              stream_mode="updates"):
        for node, out in event.items():
            msg = out["messages"][-1]
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    print(f"  🔧 {tc['name']}({tc['args']})")
            elif getattr(msg, "content", ""):
                print(f"  🤖 {msg.content}")


if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "demo"}}
    # ① 多工具自主规划：一句话连调天气+计算
    run("北京今天多少度？把这个温度乘以 4 是多少？", cfg)
    # ② RAG 检索中文商品库
    run("我想买点早餐，有没有牛奶和面包推荐？", cfg)
    # ③ 多轮记忆：指代上一轮结果，不重报数字
    run("把刚才北京温度算出的那个结果再乘以 2。", cfg)
    print("\n✅ 一个图同时跑通：多工具规划 + RAG + 多轮记忆")
