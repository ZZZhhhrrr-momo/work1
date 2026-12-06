"""一个简易的 LangGraph 主从架构，支持根据中间工具结果动态改写结果。

流程：
    master_plan -> slave_execute -> master_adjust
                         ^                 |
                         +------ 未完成 ----+
                                           |
                                        finalize

其中 master_adjust 可以：
1. rewrite：保留原草稿，在其后追加新信息并调整计划；
2. overwrite：用权威的工具结果替换原草稿，避免旧假设残留。
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


Action = Literal["rewrite", "overwrite"]


class ToolResult(TypedDict):
    step: int
    tool: str
    args: dict[str, Any]
    output: Any
    ok: bool
    hint: str


class Revision(TypedDict):
    action: Action
    reason: str
    content: str


class State(TypedDict, total=False):
    task: str

    # plan 是待执行步骤。每一步都会交给从节点，但主节点可以随时重写它。
    plan: list[dict[str, Any]]
    turn: int
    max_turns: int

    # draft 是主节点当前维护的答案；slave_output 是从节点的最新执行摘要。
    draft: str
    slave_output: str

    tool_results: Annotated[list[ToolResult], operator.add]
    revisions: Annotated[list[Revision], operator.add]

    final_answer: str


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _evaluate_expression(expression: str) -> int | float:
    """只计算四则运算，避免直接使用 eval。"""

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = visit(node.left)
            right = visit(node.right)
            result = _BINARY_OPERATORS[type(node.op)](left, right)
            return int(result) if float(result).is_integer() else result
        raise ValueError(f"不支持的表达式：{expression}")

    return visit(ast.parse(expression, mode="eval"))


def calculate(expression: str) -> dict[str, Any]:
    value = _evaluate_expression(expression)
    return {"value": value, "display": str(value)}


def compare(value: float, threshold: float) -> dict[str, Any]:
    passed = value >= threshold
    relation = "大于等于" if passed else "小于"
    return {
        "value": value,
        "threshold": threshold,
        "passed": passed,
        "message": f"{value} {relation}阈值 {threshold}",
    }


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "calculate": calculate,
    "compare": compare,
}


def rewrite_draft(current: str, new_fact: str) -> str:
    """重写：保留已有上下文，并加入新观察。"""
    if not current:
        return new_fact
    return f"{current}\n{new_fact}"


def overwrite_draft(_current: str, replacement: str) -> str:
    """覆写：丢弃旧草稿，以最新的权威结果为准。"""
    return replacement


def _apply_revision(action: Action, current: str, new_content: str) -> str:
    if action == "overwrite":
        return overwrite_draft(current, new_content)
    return rewrite_draft(current, new_content)


def master_plan(state: State) -> dict[str, Any]:
    """主节点先生成初始计划；运行过程中还可以继续调整 plan。"""
    return {
        "plan": [{"tool": "calculate", "args": {"expression": "23 * 4 + 7"}}],
        "draft": "主节点：先计算表达式，再根据中间结果决定下一步。",
        "slave_output": "",
        "turn": 0,
        "max_turns": 6,
    }


def slave_execute(state: State) -> dict[str, Any]:
    """从节点只执行当前计划中的第一步，并报告结果与上下文提示。"""
    plan = list(state.get("plan", []))
    if not plan:
        return {"slave_output": "从节点：没有待执行步骤。"}

    step = plan.pop(0)
    tool_name = step["tool"]
    args = step.get("args", {})
    tool = TOOLS[tool_name]

    try:
        output = tool(**args)
        ok = True
        hint = "calculation_ready" if tool_name == "calculate" else "verification_ready"
    except Exception as exc:
        output = {"error": str(exc)}
        ok = False
        hint = "tool_failed"

    result: ToolResult = {
        "step": len(state.get("tool_results", [])) + 1,
        "tool": tool_name,
        "args": args,
        "output": output,
        "ok": ok,
        "hint": hint,
    }
    return {
        "plan": plan,
        "tool_results": [result],
        "slave_output": f"从节点执行 {tool_name}({args})，结果：{output}",
    }


def master_adjust(state: State) -> dict[str, Any]:
    """主节点消费最新工具结果，决定改写方式并动态调整后续计划。"""
    latest = state["tool_results"][-1]
    current_draft = state.get("draft", "")
    plan = list(state.get("plan", []))
    turn = state.get("turn", 0) + 1

    if not latest["ok"]:
        action: Action = "overwrite"
        content = f"工具执行失败，主节点停止当前计划：{latest['output']['error']}"
        plan = []
        reason = "工具失败，覆写草稿并结束计划"
    elif latest["tool"] == "calculate":
        value = latest["output"]["value"]
        threshold = 90
        action = "rewrite"
        content = f"中间计算结果为 {value}。"
        reason = "得到新的中间结果，追加到主节点草稿"

        # 这里体现动态调整：下一个工具由 99 这个中间结果决定。
        if value >= threshold:
            plan.append(
                {"tool": "compare", "args": {"value": value, "threshold": threshold}}
            )
            content += f" 因为结果大于等于 {threshold}，追加阈值校验步骤。"
            reason += "，并动态追加 compare 步骤"
    elif latest["tool"] == "compare":
        action = "overwrite"
        content = f"最终结论：{latest['output']['message']}，校验通过。"
        reason = "比较工具给出权威结论，覆写旧草稿"
        plan = []
    else:
        action = "rewrite"
        content = f"收到工具 {latest['tool']} 的结果：{latest['output']}"
        reason = "普通工具结果，追加到草稿"

    updated_draft = _apply_revision(action, current_draft, content)
    return {
        "draft": updated_draft,
        "plan": plan,
        "turn": turn,
        "revisions": [
            {
                "action": action,
                "reason": reason,
                "content": updated_draft,
            }
        ],
    }


def route_after_master(state: State) -> str:
    if state.get("turn", 0) >= state.get("max_turns", 6):
        return "finalize"
    return "slave" if state.get("plan") else "finalize"


def finalize(state: State) -> dict[str, Any]:
    return {"final_answer": state.get("draft", "")}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("master_plan", master_plan)
    graph.add_node("slave_execute", slave_execute)
    graph.add_node("master_adjust", master_adjust)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "master_plan")
    graph.add_edge("master_plan", "slave_execute")
    graph.add_edge("slave_execute", "master_adjust")
    graph.add_conditional_edges(
        "master_adjust",
        route_after_master,
        {"slave": "slave_execute", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


app = build_graph()


if __name__ == "__main__":
    result = app.invoke(
        {
            "task": "计算 23 * 4 + 7，并判断结果是否达到 90。",
            "tool_results": [],
            "revisions": [],
        }
    )

    print("=== 执行记录 ===")
    for item in result["tool_results"]:
        print(f"{item['step']}. {item['tool']} -> {item['output']} (hint={item['hint']})")

    print("\n=== 主节点重写记录 ===")
    for index, revision in enumerate(result["revisions"], start=1):
        print(f"{index}. {revision['action']}: {revision['reason']}")

    print("\n=== 最终结果 ===")
    print(result["final_answer"])
