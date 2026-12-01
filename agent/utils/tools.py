import time
from langgraph.graph import StateGraph
from langchain_core.tools import tool
import requests


# def send_query(query: str):
#     time.sleep(3)
#     return 'lot of info'


@tool
def get_current_time() -> str:
    """ return current date and time"""
    return time.localtime(time.time())


# @tool
# def set_cron_task(prompt: str, frequency: str, graph: StateGraph):
#     pass