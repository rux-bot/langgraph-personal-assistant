from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()


# ══════════════════════════════════════════
# 工具：跟之前完全一样
# ══════════════════════════════════════════

@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数相乘的结果。"""
    return a * b


@tool
def get_weather(city: str) -> str:
    """查询某个城市今天的天气，返回温度和天气状况。"""
    return f"{city}今天晴，25摄氏度。"


# ══════════════════════════════════════════
# 图：跟之前完全一样（节点→工具→回头边→记忆）
# ══════════════════════════════════════════

tools = [multiply, get_weather]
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
builder.add_edge("tools", "chatbot")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# ══════════════════════════════════════════
# 新东西：while True 输入循环（图以外的事）
# ══════════════════════════════════════════

config = {"configurable": {"thread_id": "user-1"}}

print("🤖 聊天机器人已启动！输入 '退出' 结束对话。")
print("试试问：北京几度？乘以3是多少？\n")

while True:                          # while = 当…时  True = 真  → "永远循环，直到遇到 break"
    user_input = input("你: ")       # input() = 等你在键盘打字 + 按回车

    if user_input == "退出":         # if = 如果  ==  = 比较两边是否相等
        print("👋 再见！")
        break                        # break = 打破循环，跳出 while

    # ---- 图开始跑 ----
    for event in graph.stream(
        {"messages": [user_input]},
        config,
        stream_mode="updates",       # 节点级别，看每一步
    ):
        for node_name, node_output in event.items():
            if node_name == "chatbot" and "messages" in node_output:
                msg = node_output["messages"][-1]

                # 模型要调工具 → 打印调用信息
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"🔧 [{tc['name']}]({tc['args']})")

                # 模型直接回复 → 打印回复内容
                elif hasattr(msg, "content") and msg.content:
                    print(f"🤖: {msg.content}")

    print()  # 空一行，让下一轮看着清爽
