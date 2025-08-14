# features/supervisor.py
import logging, json, re
from typing import Any, List, Dict, Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from features.models import AgentState, Task
from features.prompts import SUPERVISOR_PROMPT

logger = logging.getLogger(__name__)

# ---------------- LLM config ----------------
def get_llm():
    return ChatOllama(model="llama3.1:latest", temperature=0)

# ------------- Robust JSON extractor -------------
def _safe_parse_tasks(raw_text: str) -> List[Dict[str, Any]]:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z0-9_-]*\n?|```$", "", txt, flags=re.MULTILINE)
    txt = (txt.replace("\ufeff", "").replace("\u200b", "").replace("\xa0", " "))
    txt = txt.replace("{{", "{").replace("}}", "}")
    m = re.search(r"\[[\s\S]*\]", txt)
    if not m:
        raise ValueError("No JSON array found in LLM output")
    arr = m.group(0)
    data = json.loads(arr)
    if not isinstance(data, list):
        raise ValueError("Top-level JSON must be an array of tasks")
    return data

# ------------- NL → direct INSERT planner -------------
INSERT_PATTERNS = [
    r"insert (?:the )?subgraph\s+(?P<path>\S+)\s+after\s+(?:tensor|tensors)\s+(?P<tensors>.+)$",
    r"insert (?:the )?subgraph\s+after\s+(?:tensor|tensors)\s+(?P<tensors>.+?)\s+(?:using|with)\s+(?:file\s+)?(?P<path>\S+)$",
    r"insert (?:the )?subgraph\s+after\s+(?:tensor|tensors)\s+(?P<tensors>.+)$",
]

def _nl_to_insert_task(user_prompt: str) -> Optional[Dict[str, Any]]:
    lp = user_prompt.lower()
    if "insert" not in lp or "subgraph" not in lp:
        return None
    path: Optional[str] = None
    tensors: Optional[List[str]] = None
    for pat in INSERT_PATTERNS:
        m = re.search(pat, user_prompt, flags=re.IGNORECASE)
        if not m: 
            continue
        if m.groupdict().get("path"):
            path = m.group("path").strip().strip('"').strip("'")
        if m.groupdict().get("tensors"):
            raw = re.sub(r"\s+and\s+", ",", m.group("tensors").strip(), flags=re.IGNORECASE).rstrip(".")
            parts = [p.strip() for p in re.split(r"[,\s]+", raw) if p.strip()]
            tensors = parts or None
        if tensors:
            break
    if not tensors:
        return None
    insertion_str = tensors[0] if len(tensors) == 1 else ", ".join(tensors)  # Task expects string
    args = {"insertion_tensors": insertion_str}
    if path:
        args["subgraph_path"] = path
    return {
        "subtasks": [
            Task(agent="Cleaning Agent", action="clean_graph", arguments={}).model_dump(),
            Task(agent="Subgraph Agent", action="insert_subgraph", arguments=args).model_dump(),
        ]
    }

# ------------- NL → direct TOPOLOGY planner -------------
def _nl_to_topology_tasks(user_prompt: str) -> Optional[Dict[str, Any]]:
    up = user_prompt.strip().lower()

    tasks: List[Dict[str, Any]] = []

    # list all node names
    if re.search(r"\b(list|show|print)\b.*\b(all )?(node names|nodes)\b", up):
        tasks.append(Task(agent="Topology Agent", action="get_all_node_names", arguments={}).model_dump())

    # global IO
    if re.search(r"(input.*output.*names|global\s*io|graph(?:'s)?\s*input.*output)", up):
        tasks.append(Task(agent="Topology Agent", action="get_global_io_names", arguments={}).model_dump())

    # predecessors of 'X'
    m_pre = re.search(r"predecessors of ['\"]?([\w\.\-:/]+)['\"]?", up)
    if m_pre:
        nodename = m_pre.group(1)
        tasks.append(Task(agent="Topology Agent", action="get_predecessor_nodeobjs", arguments={"nodename": nodename}).model_dump())

    # successors of 'X'
    m_suc = re.search(r"successors of ['\"]?([\w\.\-:/]+)['\"]?", up)
    if m_suc:
        nodename = m_suc.group(1)
        tasks.append(Task(agent="Topology Agent", action="get_successor_nodeobjs", arguments={"nodename": nodename}).model_dump())

    if not tasks:
        return None

    # Add a single Cleaning step if any Topology task is present
    return {
        "subtasks": [
            Task(agent="Cleaning Agent", action="clean_graph", arguments={}).model_dump(),
            *tasks,
        ]
    }

# ---------------- Main supervisor_node ----------------
def supervisor_node(state: AgentState):
    user_prompt = state["input"]

    # 0) NL → direct INSERT (no LLM/JSON)
    direct_insert = _nl_to_insert_task(user_prompt)
    if direct_insert:
        logger.info("Supervisor: direct insert plan from NL: %s", direct_insert)
        return direct_insert

    # 1) NL → direct TOPOLOGY (no LLM/JSON)
    direct_topo = _nl_to_topology_tasks(user_prompt)
    if direct_topo:
        logger.info("Supervisor: direct topology plan from NL: %s", direct_topo)
        return direct_topo

    # 2) Fall back to LLM planning
    llm = get_llm()
    prompt = SUPERVISOR_PROMPT.replace("{user_prompt}", user_prompt)

    system = SystemMessage(content=(
        "You are a Supervisor AI Agent. Your ONLY output must be a single, "
        "well-formed JSON array of task objects, e.g. "
        '[{"agent":"Topology Agent","action":"get_all_node_names","arguments":{}}]. '
        "Do NOT include any extra text, labels, or markdown fences."
    ))
    human = HumanMessage(content=prompt)

    try:
        resp = llm.invoke([system, human])
        raw_text = resp.content
        logger.info("Supervisor raw_text >>> %r", raw_text)
        tasks = _safe_parse_tasks(raw_text)
    except Exception as e:
        logger.error("Supervisor LLM or parsing failed, using fallback: %s", e)
        tasks = [
            Task(agent="Cleaning Agent", action="clean_graph", arguments={}).model_dump(),
            Task(agent="Topology Agent", action="get_all_node_names", arguments={}).model_dump(),
        ]

    # 3) Policy: allow only Subgraph insert; drop other Subgraph actions (until we add them)
    tasks = [
        t for t in tasks
        if not (t.get("agent") == "Subgraph Agent" and t.get("action") != "insert_subgraph")
    ]

    # 4) Minimal task validation
    valid = []
    for t in tasks:
        if not isinstance(t, dict): 
            continue
        if not {"agent", "action", "arguments"} <= set(t.keys()):
            continue
        if not isinstance(t["arguments"], dict):
            t["arguments"] = {}
        valid.append(t)
    tasks = valid or [Task(agent="Cleaning Agent", action="clean_graph", arguments={}).model_dump()]

    # 5) Ensure one Cleaning step before Topology/Subgraph work
    agents = [t.get("agent") for t in tasks]
    if any(a in ("Topology Agent","Subgraph Agent") for a in agents) and "Cleaning Agent" not in agents:
        tasks.insert(0, Task(agent="Cleaning Agent", action="clean_graph", arguments={}).model_dump())

    logger.info("Supervisor subtasks: %s", tasks)
    return {"subtasks": tasks}
