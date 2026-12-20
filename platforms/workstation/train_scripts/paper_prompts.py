"""Frozen prompt-only interventions on Qwen3. No gold or case metadata."""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "prompts"
NATIVE = ("schema", "examples", "format_hint", "tools_role")
DESCRIPTIONS = {
    "get_jetson_status": "Read board load, available memory, disk usage, thermal zones and fan RPM. Use for system-wide status and temperatures, not process rankings, GPU load or power. Takes no arguments.",
    "get_gpu_and_power": "Read current GPU load, GPU frequency, INA3221 power rails and power mode. Use for graphics activity or power, not board temperature or CPU load. Takes no arguments.",
    "get_service_health": "Check whether the local HTTP service endpoint responds and measure latency. For log contents or counts of warnings and errors use a log query instead. Takes no arguments.",
    "get_service_logs_tail": "Read the most recent service log lines and counts of errors and warnings, not live HTTP availability. Optional lines is an integer from 1 to 100, default 20. Do not pass a string or a file path.",
    "get_process_memory_history": "Sample the target process RSS in KiB over time. Use for memory growth or leak checks, not current process rankings or board memory. Optional samples is an integer from 3 to 10, default 5. Do not pass a process ID.",
    "get_top_processes": "Rank host processes by current CPU usage or resident memory, not historical growth or system load. Optional by is a string: cpu for CPU (default), rss for memory. Optional limit is an integer from 1 to 10, default 5. Do not pass memory as the sort key.",
}
EXAMPLES = {
    "get_service_logs_tail": {"lines": 12},
    "get_process_memory_history": {"samples": 6},
    "get_top_processes": {"by": "rss", "limit": 4},
}


def system_for(name):
    base = (ROOT / "base.md").read_text()
    if name in ARRAY:
        return IFFC
    if name in TEXT:
        return (
            base
            + PFC
            + (DECISION if name.startswith("decision") else "")
            + (SCOPE if name == "decision_scope" else "")
        )
    if name == "format_hint":
        base += (
            "\nUse the exact same format of function parameter values as the examples "
            "in the function definition. Use values requested by the user."
        )
    return base


def tools_for(name, tools):
    result = copy.deepcopy(tools)
    for entry in result:
        fn = entry["function"]
        key = fn["name"]
        if name == "schema":
            fn["description"] = DESCRIPTIONS[key]
        if name in ("examples", "format_hint", "iffc_examples"):
            fn["description"] += " Example arguments: " + json.dumps(
                EXAMPLES.get(key, {})
            )
    return result


def render(tokenizer, messages, tools, method):
    kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prefix = ""
    if tools and method in ARRAY + TEXT:
        messages = copy.deepcopy(messages)
        definitions = json.dumps([t["function"] for t in tools], ensure_ascii=False)
        if method == "pfc_role":
            prefix = "<|im_start|>tools\n" + definitions + "<|im_end|>\n"
            definitions = "See the preceding tools message."
        messages[0]["content"] = messages[0]["content"].replace(
            "{available_functions}", definitions
        )
        tools = None
    text = tokenizer.apply_chat_template(messages, tools=tools, **kw)
    if method == "tools_role":
        # Move only the definitions. Keep Qwen's native XML output instructions in system.
        start = text.index("<tools>\n")
        end = text.index("</tools>", start) + len("</tools>")
        definitions = text[start:end]
        text = (
            "<|im_start|>tools\n"
            + definitions
            + "<|im_end|>\n"
            + text[:start]
            + "See the preceding tools message."
            + text[end:]
        )
    return prefix + text


ARRAY = ("iffc", "iffc_examples")
TEXT = ("pfc", "pfc_role", "decision", "decision_scope")
METHODS = NATIVE + ARRAY + TEXT
IFFC = """You are an expert in function calling. Decide whether the user request needs one or more functions and choose suitable arguments.
Available functions:
{available_functions}
Return only a JSON array. Return [] if no function is needed or the task already has all required results. Otherwise return one object per call with exactly two fields: "function_name" for the function and "parameters" for a dictionary of arguments. Match the parameter value formats shown in the function definitions. Do not repeat completed calls."""
PFC = """
You are an expert in function execution. Available functions:
{available_functions}
When a tool is needed, output only a nonempty JSON array of calls, each with exactly the keys "name" and "arguments" (an object). After observations, call any further necessary functions in the same format. Otherwise return the final diagnosis object described above. Do not repeat completed calls."""
DECISION = """
Start each response with the literal marker <|use_tool|> before a call array or <|answer|> before a final diagnosis object."""
SCOPE = """
Immediately after the marker, write a single decision category: SINGLE, PARALLEL, CONDITIONAL, or FINAL. Then write the JSON. Do not include explanations."""


def parse(method, text):
    """Return native-style pairs and the final payload. Reject malformed envelopes."""
    if method in ("decision", "decision_scope"):
        marker = next(
            (m for m in ("<|use_tool|>", "<|answer|>") if text.startswith(m)), None
        )
        if not marker:
            raise ValueError("missing decision marker")
        text = text[len(marker) :].strip()
        if method == "decision_scope":
            scope, text = text.split(None, 1)
            if scope not in ("SINGLE", "PARALLEL", "CONDITIONAL", "FINAL"):
                raise ValueError("invalid category")
            if (scope == "FINAL") != (marker == "<|answer|>"):
                raise ValueError("decision category mismatch")
        if (marker == "<|use_tool|>") != text.startswith("["):
            raise ValueError("decision payload mismatch")
    obj = json.loads(text)
    if method in TEXT and isinstance(obj, dict) and "name" not in obj:
        return [], text
    if not isinstance(obj, list) or (method in TEXT and not obj):
        raise ValueError("invalid call array")
    name, args = (
        ("function_name", "parameters") if method in ARRAY else ("name", "arguments")
    )
    calls = []
    for item in obj:
        if (
            not isinstance(item, dict)
            or set(item) != {name, args}
            or not isinstance(item[name], str)
            or not isinstance(item[args], dict)
        ):
            raise ValueError("invalid call")
        calls.append((item[name], item[args]))
    return calls, text
