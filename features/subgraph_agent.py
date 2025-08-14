# features/subgraph_agent.py

import logging
import os
import onnx
from onnx import helper
from features.models import AgentState
from src.onnx_graph_utils import OnnxGraphUtils  # keep your existing import path
import re
logger = logging.getLogger(__name__)

DEFAULT_SUBGRAPH_PATH = "subgraph.onnx"

def _load_subgraph_from_path(path: str) -> onnx.onnx_ml_pb2.GraphProto:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Subgraph ONNX file not found: {path}")
    m = onnx.load(path)
    try:
        m = onnx.shape_inference.infer_shapes(m)
    except Exception:
        pass
    return m.graph

def _handle_insert_subgraph(state: AgentState):
    """
    Required in current subtask.arguments:
      - insertion_tensors: str | List[str]   (e.g., "a, b" or ["a","b"])
      - subgraph_path: str (optional; defaults to DEFAULT_SUBGRAPH_PATH)
    """
    task = state["subtasks"][0]
    args = task.get("arguments", {})

    insertion_tensors = args.get("insertion_tensors")
    subgraph_path = args.get("subgraph_path", DEFAULT_SUBGRAPH_PATH)

    # Normalize "insertion_tensors": accept "a", "a, b", "a and b", or ["a","b"] → List[str]
    if isinstance(insertion_tensors, str):
        cleaned = re.sub(r"\s+and\s+", ",", insertion_tensors.strip(), flags=re.IGNORECASE)
        parts = [p.strip() for p in re.split(r"[,\s]+", cleaned) if p.strip()]
        insertion_tensors = parts
    elif isinstance(insertion_tensors, list):
        insertion_tensors = [str(x).strip() for x in insertion_tensors if str(x).strip()]
    else:
        insertion_tensors = []

    # Guard: must have at least one tensor
    if not insertion_tensors:
        msg = ("Subgraph Agent: 'insertion_tensors' required "
               '(e.g., {"insertion_tensors": ["conv_out"]} or "conv_out, add_out").')
        results = state.get("task_results", []) + [msg]
        return {
            "model_graph": state["model_graph"],
            "output_message": msg,
            "task_results": results,
            "subtasks": state["subtasks"][1:],   # CONSUME TASK
        }

    # Load the subgraph model
    try:
        subgraph = _load_subgraph_from_path(subgraph_path)
    except Exception as e:
        msg = f"Subgraph Agent: couldn't load subgraph '{subgraph_path}': {e}"
        results = state.get("task_results", []) + [msg]
        return {
            "model_graph": state["model_graph"],
            "output_message": msg,
            "task_results": results,
            "subtasks": state["subtasks"][1:],   # CONSUME TASK
        }

    # Do the insertion using your utils
    try:
        new_graph = OnnxGraphUtils.insert_subgraph(state["model_graph"], subgraph, insertion_tensors)

        # Optional: save an artifact; ignore errors
        try:
            onnx.save(helper.make_model(new_graph, producer_name="subgraph_agent_insert"),
                      "model_after_insert.onnx")
        except Exception as e:
            logger.warning("Subgraph Agent: save artifact failed: %s", e)

        msg = f"Inserted subgraph at {insertion_tensors} using '{subgraph_path}'."
        results = state.get("task_results", []) + [msg]
        return {
            "model_graph": new_graph,
            "output_message": msg,
            "task_results": results,
            "subtasks": state["subtasks"][1:],   # CONSUME TASK
        }
    except Exception as e:
        msg = f"Subgraph Agent: insert_subgraph failed: {e}"
        results = state.get("task_results", []) + [msg]
        return {
            "model_graph": state["model_graph"],  # keep original graph
            "output_message": msg,
            "task_results": results,
            "subtasks": state["subtasks"][1:],    # CONSUME TASK
        }


# Dispatch table: insert-only for now
_SUBGRAPH_HANDLERS = {
    "insert_subgraph": _handle_insert_subgraph,
}

def call_subgraph_agent(state: AgentState):
    if not state.get("subtasks"):
        return state
    action = state["subtasks"][0].get("action")
    handler = _SUBGRAPH_HANDLERS.get(action)
    if not handler:
        msg = f"Subgraph Agent: '{action}' is disabled; only 'insert_subgraph' supported."
        results = state.get("task_results", []) + [msg]
        return {
            "model_graph": state["model_graph"],
            "output_message": msg,
            "task_results": results,
            "subtasks": state["subtasks"][1:],   # CONSUME TASK
        }
    return handler(state)

