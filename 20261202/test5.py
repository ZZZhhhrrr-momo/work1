from langgraph.graph import StateGraph, START, END
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver

class State(TypedDict):
    foo:list[int]
    a:int
    b:int



def node1(state:State) -> State:

    foo_int = state["a"] + state["b"]
    return {"foo":state['foo']+ [foo_int], "a": state["a"] + 1, "b": state["b"] + 1}


#条件边函数
def cond_edge(state:State) -> str:

    if state["foo"][-1] > 10:
        return END
    else:
        return "node1"

graph = StateGraph(State)

graph.add_node("node1", node1)

graph.add_edge(START, "node1")

graph.add_conditional_edges("node1",cond_edge,["node1",END])


checkpoint = InMemorySaver()

compiled_graph = graph.compile(checkpointer=checkpoint)

res = compiled_graph.invoke({"a": 1, "b": 2, "foo": []})

print(res)



res2 = compiled_graph.invoke({"a": 10, "b": 10,"foo": []})


print(res2)



