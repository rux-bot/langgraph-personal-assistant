from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()


@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数相乘的结果。参数 a 和 b 是相乘的两个整数。"""
    return a * b


@tool
def get_weather(city: str) -> str:
    """查询某个城市今天的天气，返回温度和天气状况。参数 city 是城市名。"""
    return f"{city}今天晴，25摄氏度。"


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

config = {"configurable": {"thread_id": "user-1"}}

# ═══════════════════════════════════════════════════════════
# ⭐ 核心实验：一个需要连续调用两个工具的连环问题
# ═══════════════════════════════════════════════════════════
question = "北京今天多少度？如果把这个温度乘以 3 是多少？"
print(f"用户: {question}")
print("=" * 60)

# 用 stream 遍历每一步，看看模型到底调了几次工具
for event in graph.stream({"messages": [question]}, config):
    for node_name, node_output in event.items():
        print(f"\n📌 节点 [{node_name}] 输出:")
        if "messages" in node_output:
            for msg in node_output["messages"]:
                msg_type = type(msg).__name__
                print(f"  类型: {msg_type}")

                # AIMessage 里有 tool_calls → 模型要调工具
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"  🔧 调用工具: {tc['name']}({tc['args']})")

                # ToolMessage → 工具执行完了，返回结果
                elif msg_type == "ToolMessage":
                    print(f"  📦 工具返回: {msg.content}")

                # 纯文字 AIMessage → 最终回复
                elif msg_type == "AIMessage" and msg.content:
                    print(f"  💬 最终回复: {msg.content}")

print("\n" + "=" * 60)
print("✅ 看到没：chatbot → tools → chatbot → tools → chatbot，自动转了两圈！")
