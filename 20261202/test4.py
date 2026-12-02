#langgraph


from langgraph.graph import StateGraph, START, END

from typing import TypedDict
#定义state  


class State(TypedDict):
    foo:[]
    a:int
    b:int


#定义节点函数

def node1(state:State) -> State:

    c = state['a'] + state['b']

    print(f"node1: {state['foo']}")

    return {"foo": [f"c={c}"]+state['foo']}


graph = StateGraph(State)


graph.add_node("node1", node1)

graph.add_edge(START, "node1")

graph.add_edge("node1", END)


compiled_graph = graph.compile()


res = compiled_graph.invoke({"a": 1, "b": 2, "foo": ["bar"]})

print(res)



compiled_graph.get_graph().draw_mermaid_png(output_file_path="./graph.png")
