from typing import Annotated
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from utils.tools import get_current_time

tools = [get_current_time]

llm = ChatOllama(model="qwen2.5:7b")
llm_with_tools = llm.bind_tools(tools)


class State(BaseModel):
    messages: Annotated[list, add_messages]


def agent_node(state: State):
    system_prompt = SystemMessage(
        content="You are monitoring data agent. Your answers should be short"
    )
    messages_to_send = [system_prompt] + state.messages

    response = llm_with_tools.invoke(messages_to_send)
    return {"messages": [response]}


builder = StateGraph(State)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

agent = builder.compile()