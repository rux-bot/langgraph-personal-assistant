"""
多 Agent 协作（Handoff）—— 简历项目一的核心能力
================================================
一个"总机"路由器 + 两个专家 Agent，通过工具调用实现交接：

  用户 → router（分类）→ transfer_to_sales / transfer_to_support
       → 专家 Agent 处理 → 回答

核心机制：Handoff = 一个 Agent 调用"转接工具"，工具返回特殊消息，
         路由函数检测到这个消息，把对话切给下一个 Agent。

简历句：基于 LangGraph 实现多 Agent 协作工作流，通过工具调用实现
        Agent 间任务自动分发与交接（Handoff）。
"""

from typing import TypedDict, Annotated, Literal
from langgraph.graph import add_messages, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════
# 第一层：定义状态和 LLM
# ══════════════════════════════════════════════════════════

class State(TypedDict):
    messages: Annotated[list, add_messages]
    # next_agent 是 Handoff 的关键——记录"下一个该谁"
    next_agent: str

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# ══════════════════════════════════════════════════════════
# 第二层：定义"转接工具"
# ══════════════════════════════════════════════════════════
# 这些工具本身不干实事——它们的作用是发出"转接信号"。
# Agent 调用 transfer_to_sales = 告诉系统"我要把对话交给销售"。

@tool
def transfer_to_sales() -> str:
    """当用户想了解商品、价格、推荐、购买时，调用此工具转接给销售顾问。"""
    return "已转接给销售顾问。"

@tool
def transfer_to_support() -> str:
    """当用户有投诉、售后问题、退换货、使用困难时，调用此工具转接给客服。"""
    return "已转接给客服。"

# ══════════════════════════════════════════════════════════
# 第三层：三个 Agent 节点
# ══════════════════════════════════════════════════════════

# --- Agent 1: 路由器（总机）---
# 只干一件事：判断用户要找谁，调转接工具。
router_tools = [transfer_to_sales, transfer_to_support]
router_llm = llm.bind_tools(router_tools)

def router(state):
    """路由器：分析用户意图，调用对应的转接工具。"""
    system = """你是一个客服总机。你的唯一职责是判断用户需要哪个专家：
- 想了解商品、价格、推荐、购买 → 调用 transfer_to_sales
- 有投诉、售后、退换货、使用问题 → 调用 transfer_to_support

不要自己回答用户的问题，只做转接。"""
    messages = [("system", system)] + state["messages"]
    reply = router_llm.invoke(messages)
    return {"messages": [reply]}


# --- Handoff 节点：执行转接工具，把结果塞回 messages ---
# 路由器调了 transfer_to_xxx → 这里真正执行它，产生 ToolMessage
# 这样后续 Agent 收到的 messages 里 tool_calls 后面跟着 tool 响应，不会报 400
def execute_handoff(state):
    """执行路由器的转接工具调用，返回 ToolMessage。"""
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        tc = last_msg.tool_calls[0]
        # 执行对应的工具函数
        if tc["name"] == "transfer_to_sales":
            result = transfer_to_sales.invoke({})
        elif tc["name"] == "transfer_to_support":
            result = transfer_to_support.invoke({})
        else:
            result = "未知转接"
        return {"messages": [ToolMessage(content=result, tool_call_id=tc["id"])]}
    return {"messages": []}


# --- Agent 2: 销售顾问 ---
# 有真实工具（商品检索），能干活。
@tool
def search_products(query: str) -> str:
    """搜索商品目录，返回相关商品信息。参数 query 是商品关键词。"""
    products = {
        "牛奶": "有机全脂牛奶 1L ¥12.8 | 低脂酸奶 200g×4 ¥15.9 | 燕麦奶 1L ¥19.9",
        "面包": "全麦吐司面包 ¥9.9 | 蓝莓贝果 ¥8.5",
        "咖啡": "现磨咖啡豆 250g ¥45 | 雀巢速溶咖啡 ¥39",
        "水果": "进口蓝莓 125g ¥18.8 | 有机草莓 300g ¥25",
        "鸡蛋": "新鲜鸡蛋 30枚 ¥29.9",
        "巧克力": "黑巧克力 70% 100g ¥16.9 | 德芙丝滑牛奶巧克力 ¥22",
    }
    for k, v in products.items():
        if k in query:
            return v
    return "暂无该类商品，推荐看看我们的热销品：有机牛奶、全麦面包、进口蓝莓。"

sales_tools = [search_products]
sales_llm = llm.bind_tools(sales_tools)

def sales_agent(state):
    """销售顾问：帮用户选商品、查价格、做推荐。"""
    system = """你是销售顾问。帮用户推荐商品、查询价格。
回答简洁友好，用中文。推荐商品时给出具体名称和价格。"""
    messages = [("system", system)] + state["messages"]
    reply = sales_llm.invoke(messages)
    return {"messages": [reply]}


# --- Agent 3: 客服专员 ---
# 没有工具，纯靠 LLM 回答售后问题。
def support_agent(state):
    """客服专员：处理投诉、售后、退换货。"""
    system = """你是客服专员。处理用户的投诉和售后问题。
态度诚恳，给出具体解决方案（退款、换货、补偿等）。
用中文回答，简洁专业。"""
    messages = [("system", system)] + state["messages"]
    reply = llm.invoke(messages)
    return {"messages": [reply]}


# ══════════════════════════════════════════════════════════
# 第四层：路由函数（Handoff 的核心）
# ══════════════════════════════════════════════════════════
# Handoff 节点执行完转接工具后，看它返回的 ToolMessage 里
# 包含"销售"还是"客服"，决定下一站。

def route_after_handoff(state) -> Literal["sales_agent", "support_agent", "__end__"]:
    """看 Handoff 节点的输出，决定交给哪个专家。"""
    last_msg = state["messages"][-1]
    if isinstance(last_msg, ToolMessage):
        if "销售" in last_msg.content:
            return "sales_agent"
        elif "客服" in last_msg.content:
            return "support_agent"
    return "__end__"


# 专家 Agent 之后：有工具调用 → 执行工具 → 回专家；没有 → END
# （这里用的是预制的 tools_condition，和 personal_assistant 一样）


# ══════════════════════════════════════════════════════════
# 第五层：组图
# ══════════════════════════════════════════════════════════
#
#  START → router → handoff_executor →(route_after_handoff)→ sales_agent → END
#                                      → support_agent → END
#
#  router: LLM 判断转给谁，吐 tool_calls
#  handoff_executor: 真正执行转接工具，产生 ToolMessage
#  route_after_handoff: 看 ToolMessage 内容选专家
#  sales_agent: 有 search_products 工具，内部 ReAct
#  support_agent: 纯 LLM 回答
#
builder = StateGraph(State)

# 节点
builder.add_node("router", router)
builder.add_node("handoff_executor", execute_handoff)   # 新增：执行转接
builder.add_node("sales_agent", sales_agent)
builder.add_node("support_agent", support_agent)
builder.add_node("sales_tools", ToolNode(sales_tools))  # 销售的工具执行

# 边
builder.add_edge(START, "router")
builder.add_edge("router", "handoff_executor")                  # 路由器→执行转接
builder.add_conditional_edges("handoff_executor", route_after_handoff)  # 转接→专家
builder.add_edge("sales_tools", "sales_agent")                  # 工具结果回销售
builder.add_edge("support_agent", END)                          # 客服回答完就结束

# 销售 Agent 内部：有工具调用 → 执行；没有 → 结束
def sales_route(state) -> Literal["sales_tools", "__end__"]:
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "sales_tools"
    return "__end__"

builder.add_conditional_edges("sales_agent", sales_route)

graph = builder.compile(checkpointer=MemorySaver())


# ══════════════════════════════════════════════════════════
# 验证
# ══════════════════════════════════════════════════════════

def run(question, config):
    print(f"\n{'='*50}")
    print(f"你: {question}")
    print(f"{'='*50}")
    for event in graph.stream({"messages": [question]}, config,
                              stream_mode="updates"):
        for node, out in event.items():
            msgs = out.get("messages", [])
            if not msgs:
                continue
            msg = msgs[-1]
            if node == "router" and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    print(f"  🔀 路由器: 决定转接至 {tc['name']}")
            elif node == "handoff_executor":
                print(f"  📞 执行转接: {msg.content}")
            elif node in ("sales_agent", "support_agent"):
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        print(f"  🔧 {node}: 调用 {tc['name']}({tc['args']})")
                elif getattr(msg, "content", ""):
                    agent_label = "🛒 销售" if "sales" in node else "🎧 客服"
                    print(f"  {agent_label}: {msg.content}")


if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "handoff-demo"}}

    # 测试 1：商品问题 → 应该转给销售
    run("有没有牛奶推荐？", cfg)

    # 测试 2：售后问题 → 应该转给客服
    run("我买的东西坏了，怎么退货？", cfg)

    # 测试 3：多轮记忆（同一 thread_id）
    run("刚才那个牛奶多少钱来着？", cfg)

    print("\n✅ 多 Agent 协作跑通：路由器 → 转接 → 专家处理 → 记忆连续")
