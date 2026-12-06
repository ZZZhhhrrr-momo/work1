"""图片中的 Text-to-SQL LangGraph 流程。

主链路：
    用户问题
      -> 意图/权限校验
      -> Schema 检索
      -> SQL 生成
      -> 多层 SQL 校验
      -> EXPLAIN + 执行
      -> 结果校验
      -> 自然语言回答

异常链路：
    - 权限不允许：直接拒绝。
    - SQL 校验失败：带着失败原因回到 SQL 生成节点重试。
    - 查询结果为空或执行异常：回到 SQL 生成节点重试。
    - 超过最大尝试次数：进入 failure 节点并输出失败原因。
"""

from __future__ import annotations

import operator
import re
import sqlite3
import sys
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class ValidationLayer(TypedDict):
    name: str
    passed: bool
    detail: str


class State(TypedDict, total=False):
    question: str

    # 意图与权限
    intent: str
    allowed: bool
    denial_reason: str

    # Schema 与 SQL
    schema: dict[str, list[str]]
    sql: str
    sql_feedback: str

    # SQL 校验
    validation_layers: list[ValidationLayer]
    sql_valid: bool

    # 执行与结果
    query_plan: list[str]
    columns: list[str]
    rows: list[dict[str, Any]]
    execution_error: str
    result_valid: bool
    result_feedback: str

    # 循环控制与输出
    attempt: int
    max_attempts: int
    answer: str
    events: Annotated[list[str], operator.add]


DB = sqlite3.connect(":memory:", check_same_thread=False)
DB.row_factory = sqlite3.Row

READ_ONLY_TABLES = {"products", "orders"}
FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|vacuum|pragma)\b",
    re.IGNORECASE,
)
FORBIDDEN_WORDS = ("删除", "修改", "更新", "插入", "清空", "建表", "删表", "授权")


def initialize_demo_database() -> None:
    """创建演示库；实际项目可换成 PostgreSQL/MySQL 等连接。"""
    DB.executescript(
        """
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            product_id INTEGER NOT NULL,
            region TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            amount REAL NOT NULL,
            order_date TEXT NOT NULL,
            FOREIGN KEY (product_id) REFERENCES products(id)
        );
        """
    )

    count = DB.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    if count:
        return

    DB.executemany(
        "INSERT INTO products(id, product_name, category) VALUES (?, ?, ?)",
        [
            (1, "笔记本电脑", "电子设备"),
            (2, "智能手机", "电子设备"),
            (3, "机械键盘", "配件"),
            (4, "显示器", "电子设备"),
        ],
    )
    DB.executemany(
        """
        INSERT INTO orders(
            id, product_id, region, quantity, unit_price, amount, order_date
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, 1, "华东", 2, 6500, 13000, "2026-11-01"),
            (2, 1, "华南", 1, 6500, 6500, "2026-11-03"),
            (3, 2, "华东", 4, 5000, 20000, "2026-11-05"),
            (4, 2, "华北", 3, 5000, 15000, "2026-11-08"),
            (5, 3, "华南", 10, 500, 5000, "2026-11-10"),
            (6, 3, "华东", 8, 500, 4000, "2026-11-12"),
            (7, 4, "华北", 2, 2500, 5000, "2026-11-15"),
            (8, 4, "华南", 1, 2500, 2500, "2026-11-18"),
            (9, 2, "华南", 2, 5000, 10000, "2026-11-20"),
            (10, 1, "华北", 1, 6500, 6500, "2026-11-23"),
        ],
    )
    DB.commit()


def intent_permission_check(state: State) -> dict[str, Any]:
    """识别查询意图，并只允许只读请求进入后续流程。"""
    question = state.get("question", "").strip()
    denied = FORBIDDEN_SQL.search(question) is not None
    denied = denied or any(word in question for word in FORBIDDEN_WORDS)

    if not question:
        return {
            "intent": "empty_request",
            "allowed": False,
            "denial_reason": "用户问题为空。",
            "events": ["意图/权限校验：问题为空，拒绝执行。"],
        }

    if denied:
        return {
            "intent": "write_or_destructive",
            "allowed": False,
            "denial_reason": "当前系统只开放只读查询，不允许写库或破坏性操作。",
            "events": ["意图/权限校验：检测到写操作或破坏性意图，拒绝执行。"],
        }

    return {
        "intent": "read_only_query",
        "allowed": True,
        "events": ["意图/权限校验：通过，允许只读查询。"],
    }


def schema_retrieval(state: State) -> dict[str, Any]:
    """从数据库中检索白名单表和字段，供后续 SQL 生成与校验使用。"""
    schema: dict[str, list[str]] = {}
    table_rows = DB.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
        ORDER BY name
        """
    ).fetchall()

    for table_row in table_rows:
        table_name = table_row["name"]
        if table_name not in READ_ONLY_TABLES:
            continue
        columns = DB.execute(f'PRAGMA table_info("{table_name}")').fetchall()
        schema[table_name] = [column["name"] for column in columns]

    table_summary = ", ".join(schema)
    return {
        "schema": schema,
        "events": [f"Schema 检索：找到表 {table_summary}。"],
    }


def sql_generation(state: State) -> dict[str, Any]:
    """根据问题生成 SQL。

    这里是可替换的确定性演示。接入大模型时，只需让该节点返回 {"sql": ...}，
    并把 sql_feedback/result_feedback 一起放入提示词。
    """
    question = state.get("question", "")
    attempt = state.get("attempt", 0) + 1

    if "产品" in question and any(word in question for word in ("销售额", "最高", "前3", "前三")):
        sql = """
        SELECT p.product_name,
               ROUND(SUM(o.amount), 2) AS total_sales
        FROM orders AS o
        JOIN products AS p ON p.id = o.product_id
        GROUP BY p.product_name
        ORDER BY total_sales DESC
        LIMIT 3
        """.strip()
    elif "地区" in question and "不存在" in question:
        # 用于演示“空/异常”分支。
        sql = """
        SELECT region, COUNT(*) AS order_count
        FROM orders
        WHERE region = '不存在的地区'
        GROUP BY region
        """.strip()
    elif "地区" in question:
        sql = """
        SELECT region, COUNT(*) AS order_count
        FROM orders
        GROUP BY region
        ORDER BY order_count DESC
        """.strip()
    elif "总金额" in question or "总销售额" in question:
        sql = "SELECT ROUND(SUM(amount), 2) AS total_amount FROM orders"
    else:
        sql = """
        SELECT product_name, category
        FROM products
        ORDER BY product_name
        """.strip()

    return {
        "sql": sql,
        "attempt": attempt,
        "sql_feedback": "",
        "validation_layers": [],
        "sql_valid": False,
        "query_plan": [],
        "columns": [],
        "rows": [],
        "execution_error": "",
        "result_valid": False,
        "result_feedback": "",
        "events": [f"SQL 生成：第 {attempt} 次生成完成。"],
    }


def multi_layer_sql_validation(state: State) -> dict[str, Any]:
    """执行安全、Schema 和 SQLite 查询计划三层校验。"""
    sql = state.get("sql", "").strip()
    schema = state.get("schema", {})
    layers: list[ValidationLayer] = []

    # 第一层：只允许单条 SELECT 或 WITH 查询。
    normalized = sql.rstrip(";")
    starts_safely = bool(re.match(r"^(select|with)\b", normalized, re.IGNORECASE))
    single_statement = ";" not in normalized
    has_forbidden = FORBIDDEN_SQL.search(normalized) is not None
    safe_passed = starts_safely and single_statement and not has_forbidden
    layers.append(
        {
            "name": "安全检查",
            "passed": safe_passed,
            "detail": "只允许单条只读查询"
            if safe_passed
            else "SQL 必须是单条 SELECT/WITH 查询，且不能包含写操作",
        }
    )

    # 第二层：检查 FROM/JOIN 引用的表是否在白名单 Schema 中。
    referenced_tables = {
        name.lower()
        for name in re.findall(
            r"\b(?:from|join)\s+([A-Za-z_][A-Za-z0-9_]*)",
            normalized,
            flags=re.IGNORECASE,
        )
    }
    unknown_tables = sorted(referenced_tables - set(schema))
    schema_passed = bool(referenced_tables) and not unknown_tables
    layers.append(
        {
            "name": "Schema 检查",
            "passed": schema_passed,
            "detail": "引用表均在白名单中"
            if schema_passed
            else f"未识别或未授权表：{', '.join(unknown_tables) or '无引用表'}",
        }
    )

    # 第三层：让 SQLite 编译查询计划，提前发现语法和字段错误。
    plan_passed = False
    plan_detail = ""
    try:
        plan_rows = DB.execute(f"EXPLAIN QUERY PLAN {normalized}").fetchall()
        plan_detail = "；".join(row["detail"] for row in plan_rows) or "查询计划已通过"
        plan_passed = safe_passed
    except sqlite3.Error as exc:
        plan_detail = f"SQL 编译失败：{exc}"
    layers.append(
        {
            "name": "查询计划检查",
            "passed": plan_passed,
            "detail": plan_detail,
        }
    )

    failed = next((layer for layer in layers if not layer["passed"]), None)
    sql_valid = failed is None
    feedback = "" if sql_valid else f"{failed['name']}失败：{failed['detail']}"
    return {
        "validation_layers": layers,
        "sql_valid": sql_valid,
        "sql_feedback": feedback,
        "events": [
            "多层 SQL 校验：通过。"
            if sql_valid
            else f"多层 SQL 校验：{feedback}"
        ],
    }


def explain_and_execute(state: State) -> dict[str, Any]:
    """先执行 EXPLAIN QUERY PLAN，再实际执行 SQL。"""
    sql = state["sql"]

    try:
        plan_rows = DB.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
        cursor = DB.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
        columns = [item[0] for item in cursor.description or []]
        query_plan = [row["detail"] for row in plan_rows]
        return {
            "query_plan": query_plan,
            "columns": columns,
            "rows": rows,
            "execution_error": "",
            "events": [f"EXPLAIN + 执行：成功返回 {len(rows)} 行。"],
        }
    except sqlite3.Error as exc:
        return {
            "query_plan": [],
            "columns": [],
            "rows": [],
            "execution_error": str(exc),
            "events": [f"EXPLAIN + 执行：异常 {exc}"],
        }


def result_validation(state: State) -> dict[str, Any]:
    """检查执行是否有异常，以及结果是否为空。"""
    error = state.get("execution_error", "")
    rows = state.get("rows", [])

    if error:
        feedback = f"空/异常：执行异常 {error}"
        valid = False
    elif not rows:
        feedback = "空/异常：查询没有返回任何数据"
        valid = False
    else:
        feedback = ""
        valid = True

    return {
        "result_valid": valid,
        "result_feedback": feedback,
        "events": [
            "结果校验：通过。"
            if valid
            else f"结果校验：{feedback}，准备回到 SQL 生成。"
        ],
    }


def natural_language_answer(state: State) -> dict[str, Any]:
    """把查询结果转换成用户可读的中文回答。"""
    rows = state.get("rows", [])
    columns = state.get("columns", [])
    question = state.get("question", "")

    if "产品" in question and {"product_name", "total_sales"}.issubset(columns):
        lines = ["销售额最高的前 3 个产品如下："]
        for index, row in enumerate(rows, start=1):
            lines.append(f"{index}. {row['product_name']}：{row['total_sales']}")
        answer = "\n".join(lines)
    elif {"region", "order_count"}.issubset(columns):
        lines = ["各地区的订单数量如下："]
        for row in rows:
            lines.append(f"- {row['region']}：{row['order_count']} 单")
        answer = "\n".join(lines)
    elif "total_amount" in columns:
        answer = f"订单总金额为：{rows[0]['total_amount']}"
    else:
        lines = ["查询结果如下："]
        for row in rows:
            values = "，".join(f"{column}={row[column]}" for column in columns)
            lines.append(f"- {values}")
        answer = "\n".join(lines)

    return {
        "answer": answer,
        "events": ["自然语言回答：生成完成。"],
    }


def access_denied(state: State) -> dict[str, Any]:
    reason = state.get("denial_reason", "请求未通过校验。")
    return {
        "answer": f"无法执行该请求：{reason}",
        "events": [f"结束：{reason}"],
    }


def failure(state: State) -> dict[str, Any]:
    reason = (
        state.get("sql_feedback")
        or state.get("result_feedback")
        or "达到最大尝试次数，查询仍未成功。"
    )
    return {
        "answer": f"查询失败：{reason}",
        "events": [f"失败分支：{reason}"],
    }


def route_after_permission(state: State) -> Literal["schema_retrieval", "access_denied"]:
    return "schema_retrieval" if state.get("allowed") else "access_denied"


def route_after_sql_validation(
    state: State,
) -> Literal["explain_and_execute", "sql_generation", "failure"]:
    if state.get("sql_valid"):
        return "explain_and_execute"
    if state.get("attempt", 0) < state.get("max_attempts", 2):
        return "sql_generation"
    return "failure"


def route_after_result_validation(
    state: State,
) -> Literal["natural_language_answer", "sql_generation", "failure"]:
    if state.get("result_valid"):
        return "natural_language_answer"
    if state.get("attempt", 0) < state.get("max_attempts", 2):
        return "sql_generation"
    return "failure"


def build_graph():
    graph = StateGraph(State)

    graph.add_node("intent_permission_check", intent_permission_check)
    graph.add_node("schema_retrieval", schema_retrieval)
    graph.add_node("sql_generation", sql_generation)
    graph.add_node("multi_layer_sql_validation", multi_layer_sql_validation)
    graph.add_node("explain_and_execute", explain_and_execute)
    graph.add_node("result_validation", result_validation)
    graph.add_node("natural_language_answer", natural_language_answer)
    graph.add_node("access_denied", access_denied)
    graph.add_node("failure", failure)

    graph.add_edge(START, "intent_permission_check")
    graph.add_conditional_edges(
        "intent_permission_check",
        route_after_permission,
        {
            "schema_retrieval": "schema_retrieval",
            "access_denied": "access_denied",
        },
    )
    graph.add_edge("schema_retrieval", "sql_generation")
    graph.add_edge("sql_generation", "multi_layer_sql_validation")
    graph.add_conditional_edges(
        "multi_layer_sql_validation",
        route_after_sql_validation,
        {
            "explain_and_execute": "explain_and_execute",
            "sql_generation": "sql_generation",
            "failure": "failure",
        },
    )
    graph.add_edge("explain_and_execute", "result_validation")
    graph.add_conditional_edges(
        "result_validation",
        route_after_result_validation,
        {
            "natural_language_answer": "natural_language_answer",
            "sql_generation": "sql_generation",
            "failure": "failure",
        },
    )

    graph.add_edge("natural_language_answer", END)
    graph.add_edge("access_denied", END)
    graph.add_edge("failure", END)
    return graph.compile()


initialize_demo_database()
app = build_graph()


def run_query(question: str) -> State:
    return app.invoke(
        {
            "question": question,
            "attempt": 0,
            "max_attempts": 2,
            "events": [],
        }
    )


if __name__ == "__main__":
    user_question = " ".join(sys.argv[1:]).strip()
    if not user_question:
        user_question = input("请输入查询问题：").strip()
    if not user_question:
        user_question = "查询销售额最高的前3个产品"

    final_state = run_query(user_question)

    print("=== 执行过程 ===")
    for event in final_state["events"]:
        print(f"- {event}")

    print("\n=== 最终回答 ===")
    print(final_state["answer"])
