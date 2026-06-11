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
	"""计算两个整数相乘的结果。"""
	return a * b


@tool
def get_weather(city: str) -> str:
	"""查询某个城市今天的天气。"""
	return f"{city}今天晴,25摄氏度。"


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

# 唯一的新东西:加记忆。和 mood.py 里那套完全一样
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# 同一个 thread_id = 同一段记忆
config = {"configurable": {"thread_id": "user-1"}}

# 第一轮:用工具算出一个数
r1 = graph.invoke({"messages": ["帮我算 3457 乘以 89"]}, config)
print("第一轮:", r1["messages"][-1].content)

# 第二轮:不重报那个数,考它记不记得刚才的结果(同时验证"记忆+工具"协同)
r2 = graph.invoke({"messages": ["把刚才那个结果再乘以 2"]}, config)
print("第二轮:", r2["messages"][-1].content)
