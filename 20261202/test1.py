from typing import Annotated, TypedDict
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和。"""
    return a + b


model = ChatOllama(model="qwen3.5:9b")
model_with_tools = model.bind_tools([add])


def agent(state: State) -> dict:
    """让模型决定回答，或者调用工具。"""
    response = model_with_tools.invoke(
        [
            SystemMessage(content="你是一个简洁的助手。需要计算时，请调用 add 工具。"),
            *state["messages"],
        ]
    )
    return {"messages": [response]}


def should_continue(state: State) -> str:
    """有工具调用就进入 tools，否则结束。"""
    last_message = state["messages"][-1]
    return "tools" if getattr(last_message, "tool_calls", None) else END


graph = StateGraph(State)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode([add]))

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, ["tools", END])
graph.add_edge("tools", "agent")  # 工具执行后回到模型，形成 agent loop

app = graph.compile()

question = input("请输入你的问题：")

result = app.invoke(
    {"messages": [HumanMessage(content=question)]},
    config={"recursion_limit": 10},
)

print(result["messages"][-1].content)
