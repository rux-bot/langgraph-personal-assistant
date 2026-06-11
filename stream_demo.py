from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, START, END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


llm = ChatOpenAI(model="gpt-4o", temperature=0)


def chatbot(state):
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()

# ═══════════════════════════════════════════════════════════
# 对比：invoke（憋大招） vs stream（打字机）
# ═══════════════════════════════════════════════════════════

question = "用三句话介绍 Python 语言，每句不超过20个字。"

print("=" * 60)
print("📦 方式一：invoke —— 等全部生成完，一次性吐出")
print("=" * 60)
result = graph.invoke({"messages": [question]})
print(result["messages"][-1].content)
print("\n👆 invoke 结束，一次性全出来。")

print("\n" + "=" * 60)
print("🌊 方式二：stream(mode='messages') —— 边生成边吐，像打字机")
print("=" * 60)

for chunk, metadata in graph.stream(
    {"messages": [question]},
    stream_mode="messages",
):
    # chunk 是一小段文字（可能是一个token，也可能是几个字）
    if chunk.content:
        print(chunk.content, end="", flush=True)
        # end=""     → 不换行，接着印
        # flush=True → 立刻刷到屏幕上，不等缓冲区攒满

print("\n\n👆 stream 结束，一个字一个字蹦出来的。")
