from typing import TypedDict, Annotated, Literal
from langgraph.graph import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# 读 .env 里的 OPENAI_API_KEY 和 OPENAI_API_BASE(中转地址)
load_dotenv()
llm = ChatOpenAI(model="gpt-4o", temperature=0.8)


# ① 定义"表格的样子":mood 只能填 good 或 bad,Literal 把取值钉死
class MoodResult(BaseModel):
	mood: Literal["good", "bad"] = Field(description="用户心情:好=good,不好=bad")


# ② 给 llm 套上"只许填这张表"的笼子。temperature=0 让判断稳定
mood_llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(MoodResult)


class State(TypedDict):
	messages: Annotated[list, add_messages]
	mood: str


def check_mood(state):
	# ③ 不再靠关键词,交给 LLM 读语义;result 是 MoodResult 对象,.mood 必是 good/bad
	result = mood_llm.invoke([
		("system", "判断用户最新这句话的情绪。开心/兴奋/好事=good,难过/沮丧/坏事=bad。"),
		("human", state["messages"][-1].content),
	])
	return {"mood": result.mood}


def luyou(state):
	if state["mood"] == "good":
		return "cheer"
	else:
		return "comfort"


def cheer(state):
	reply = llm.invoke(
		[("system", "你是个热情的朋友。结合聊天记录,用一句话为他高兴、捧场。")]
		+ state["messages"]
	)
	return {"messages": [reply]}


def comfort(state):
	reply = llm.invoke(
		[("system", "你是个温柔的朋友。结合聊天记录,用一句话温柔地安慰他。")]
		+ state["messages"]
	)
	return {"messages": [reply]}


builder = StateGraph(State)

builder.add_node("check_mood", check_mood)
builder.add_node("cheer", cheer)
builder.add_node("comfort", comfort)

builder.add_edge(START, "check_mood")
builder.add_conditional_edges("check_mood", luyou)
builder.add_edge("cheer", END)
builder.add_edge("comfort", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# 验证:这句没有"开心"二字,旧关键词法会误判成 bad→安慰;LLM 应读懂是好事→good→捧场
config = {"configurable": {"thread_id": "user-1"}}
r1 = graph.invoke({"messages": ["我中奖了,中了一百万!"]}, config)
print("判定 mood:", r1["mood"])
print("机器人回复:", r1["messages"][-1].content)
