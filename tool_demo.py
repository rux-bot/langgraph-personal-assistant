from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()


# ① 定义工具:@tool 把一个普通函数"登记"成模型能调用的工具
#    函数名(multiply)、参数、还有这行说明文字,都会被发给模型看,它据此决定要不要用
@tool
def multiply(a: int, b: int) -> int:
	"""计算两个整数相乘的结果。"""
	return a * b


@tool
def get_weather(city: str) -> str:
	"""查询某个城市今天的天气。"""
	# 真实项目这里会调天气 API;练习先写死,重点是"模型会不会想到调它"
	return f"{city}今天晴,25摄氏度。"


tools = [multiply, get_weather]

# ② 把工具"绑"到模型上:bind_tools 让模型知道"你手上有这两个工具可用"
llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm_with_tools = llm.bind_tools(tools)


class State(TypedDict):
	messages: Annotated[list, add_messages]


# ③ 模型节点:让(带工具的)模型看完整对话,自己决定——直接回答,还是请求调工具
def chatbot(state):
	return {"messages": [llm_with_tools.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
# ④ ToolNode:预制的"工具执行工"。模型说要调哪个工具,它就真的去跑,把结果塞回 messages
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")
# ⑤ tools_condition:预制的"岔路裁判"。看模型这轮有没有请求调工具:
#    有 → 去 "tools" 执行;没有 → 直接 END
builder.add_conditional_edges("chatbot", tools_condition)
# ⑥ 工具跑完,必须回到 chatbot,让模型读工具结果、再用人话回答 —— 这条边就是 ReAct 的"循环"
builder.add_edge("tools", "chatbot")

graph = builder.compile()


# 验证:问一个"模型自己算不准、必须借工具"的算式
result = graph.invoke({"messages": ["帮我算一下 3457 乘以 89 等于多少?"]})
for m in result["messages"]:
	m.pretty_print()
