# features/cleaning_agent.py

import logging
import onnx
from src.onnx_graph_utils import OnnxGraphUtils
from features.models import AgentState

logger = logging.getLogger(__name__)

def _handle_clean_graph(state: AgentState):
    # load if needed
    graph = state.get("model_graph")
    if graph is None:
        model = onnx.load("model.onnx")
        graph = model.graph

    cleaned = OnnxGraphUtils.clean_graph(graph)
    msg = "Graph cleaned and saved."
    logger.info("Cleaning Agent: %s", msg)

    results = state.get("task_results", []) + [msg]
    return {
        "model_graph":  cleaned,
        "output_message": msg,
        "subtasks":     state["subtasks"][1:],
        "task_results": results,
    }

def _handle_remove_disconnected_subgraphs(state: AgentState):
    graph = state.get("model_graph")
    # assume graph is already loaded/cleaned
    cleaned = OnnxGraphUtils.remove_disconnected_subgraphs(graph)
    msg = "Disconnected subgraphs removed."
    logger.info("Cleaning Agent: %s", msg)

    results = state.get("task_results", []) + [msg]
    return {
        "model_graph":  cleaned,
        "output_message": msg,
        "subtasks":     state["subtasks"][1:],
        "task_results": results,
    }
def _handle_order_topologically(state: AgentState):
    # load/unwrap graph
    graph = state["model_graph"]
    if graph is None:
        model = onnx.load("model.onnx")
        graph = model.graph

    # call the util
    sorted_graph = OnnxGraphUtils.order_topologically(graph)
    msg = "Graph sorted topologically."
    results = state.get("task_results", []) + [msg]

    # return new state
    return {
        "model_graph": sorted_graph,
        "output_message": msg,
        "subtasks": state["subtasks"][1:],
        "task_results": results,
    }


def call_cleaning_agent(state: AgentState):
    task   = state["subtasks"][0]
    action = task["action"]

    handler = _CLEANING_HANDLERS.get(action)
    if not handler:
        raise RuntimeError(f"Cleaning Agent: unsupported action '{action}'")

    return handler(state)

def _handle_validate_model(state: AgentState):
    graph = state.get("model_graph")
    if graph is None:
        model = onnx.load("model.onnx")
        graph = model.graph
    try:
        onnx.checker.check_graph(graph)
        msg = "Yes — this is a valid ONNX graph (onnx.checker.check_graph passed)."
        logger.info("Cleaning Agent: validation passed.")
    except onnx.checker.ValidationError as e:
        msg = f"No — the ONNX graph is invalid: {str(e)}"
        logger.warning("Cleaning Agent: validation failed: %s", e)

    results = state.get("task_results", []) + [msg]
    return {
        "model_graph":  graph,
        "output_message": msg,
        "subtasks":     state["subtasks"][1:],
        "task_results": results,
    }
# Dispatch table
_CLEANING_HANDLERS = {
    "clean_graph": _handle_clean_graph,
    "remove_disconnected_subgraphs": _handle_remove_disconnected_subgraphs,
    "order_topologically": _handle_order_topologically,
    "validate_model": _handle_validate_model,
}