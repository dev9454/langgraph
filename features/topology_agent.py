# features/topology_agent.py

import logging
import onnx
from src.onnx_graph_utils import OnnxGraphUtils
from features.models import AgentState

logger = logging.getLogger(__name__)

# ── 1) Handlers ─────────────────────────────────────────────────────────────

def _handle_get_all_node_names(state: AgentState):
    graph = state["model_graph"]
    nodes = OnnxGraphUtils.get_all_node_names(graph)
    logger.info("Topology Agent: nodes = %s", nodes)
    msg = f"Found {len(nodes)} nodes: " + ", ".join(nodes)
    results = state.get("task_results", []) + [msg]
    return {
        "node_names":     nodes,
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }

def _handle_get_predecessors(state: AgentState):
    graph = state["model_graph"]
    nodename = state["subtasks"][0]["arguments"]["nodename"]

    # Look up the node object first
    node_obj = OnnxGraphUtils.get_nodeobj_by_name(graph, nodename)
    if node_obj is None:
        # List some available names to help the user
        avail = OnnxGraphUtils.get_all_node_names(graph)
        msg = f"Node '{nodename}' not found. Available nodes include: " + ", ".join(avail[:20]) + (" ..." if len(avail) > 20 else "")
        results = state.get("task_results", []) + [msg]
        return {
            "model_graph": graph,
            "output_message": msg,
            "subtasks": state["subtasks"][1:],
            "task_results": results,
        }

    preds = OnnxGraphUtils.get_predecessor_nodeobjs(graph, nodename)
    names = [n.name for n in preds]
    msg = f"Predecessors of {nodename}: " + (", ".join(names) if names else "(none)")
    results = state.get("task_results", []) + [msg]
    return {
        "model_graph": graph,
        "output_message": msg,
        "subtasks": state["subtasks"][1:],
        "task_results": results,
    }

def _handle_get_successors(state: AgentState):
    graph = state["model_graph"]
    nodename = state["subtasks"][0]["arguments"]["nodename"]
    succs = OnnxGraphUtils.get_successor_nodeobjs(graph, nodename)
    names = [n.name for n in succs]
    logger.info("Topology Agent: successors of %s = %s", nodename, names)
    msg = f"Successors of {nodename}: " + ", ".join(names)
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }

def _handle_get_all_op_types(state: AgentState):
    graph = state["model_graph"]
    ops = OnnxGraphUtils.get_all_op_types(graph)
    sorted_ops = sorted(ops)
    logger.info("Topology Agent: op types = %s", sorted_ops)
    msg = "Operator types in graph: " + ", ".join(sorted_ops)
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }

def _handle_get_global_io_names(state: AgentState):
    graph = state["model_graph"]
    inputs, outputs = OnnxGraphUtils.get_global_io_names(graph)
    logger.info("Topology Agent: inputs = %s; outputs = %s", inputs, outputs)
    msg = f"Graph inputs: {', '.join(inputs)}; outputs: {', '.join(outputs)}"
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }
def _handle_get_nodeobjs_by_op_type(state: AgentState):
    graph = state["model_graph"]
    optype = state["subtasks"][0]["arguments"]["optype"]
    nodes = OnnxGraphUtils.get_nodeobjs_by_op_type(graph, optype)
    names = [n.name for n in nodes]
    logger.info("Topology Agent: nodes of type %s = %s", optype, names)
    msg = f"Found {len(names)} nodes of type {optype}: " + ", ".join(names)
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }

def _handle_get_node_input_shape(state: AgentState):
    graph    = state["model_graph"]
    nodename = state["subtasks"][0]["arguments"]["nodename"]
    shapes   = OnnxGraphUtils.get_node_input_shape(graph, nodename)
    # shapes is a list of dimension lists, e.g. [[1,64,224,224]]
    # format each as "1x64x224x224"
    shape_strs = ["x".join(map(str, s)) for s in shapes]
    logger.info("Topology Agent: input shapes of %s = %s", nodename, shape_strs)
    msg = f"Input shape(s) of {nodename}: " + ", ".join(shape_strs)
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }
def _handle_get_node_output_shape(state: AgentState):
    graph    = state["model_graph"]
    nodename = state["subtasks"][0]["arguments"]["nodename"]
    shapes   = OnnxGraphUtils.get_node_output_shape(graph, nodename)
    # shapes is list of lists, e.g. [[1,64,224,224]]
    shape_strs = ["x".join(map(str, s)) for s in shapes]
    logger.info("Topology Agent: output shapes of %s = %s", nodename, shape_strs)
    msg = f"Output shape(s) of {nodename}: " + ", ".join(shape_strs)
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }
def _handle_get_node_output_npdtype(state: AgentState):
    graph    = state["model_graph"]
    nodename = state["subtasks"][0]["arguments"]["nodename"]
    dtype    = OnnxGraphUtils.get_node_output_npdtype(graph, nodename)
    # Convert numpy.dtype to its name string
    dtype_str = str(dtype)
    logger.info("Topology Agent: output dtype of %s = %s", nodename, dtype_str)
    msg = f"Output NumPy dtype of {nodename}: {dtype_str}"
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }
def _handle_get_output_npdtype_of_nodes(state: AgentState):
    graph      = state["model_graph"]
    nodenames  = state["subtasks"][0]["arguments"]["nodenames"]
    dtypes     = OnnxGraphUtils.get_output_npdtype_of_nodes(graph, nodenames)
    # convert numpy.dtypes to strings
    dtype_strs = [str(dt) for dt in dtypes]
    logger.info("Topology Agent: output dtypes of %s = %s", nodenames, dtype_strs)
    msg = f"Output NumPy dtypes of {', '.join(nodenames)}: " + ", ".join(dtype_strs)
    results = state.get("task_results", []) + [msg]
    return {
        "output_message": msg,
        "subtasks":       state["subtasks"][1:],
        "task_results":   results,
        "model_graph":    graph,
    }
# ── 2) Dispatch table ────────────────────────────────────────────────────────

_TOPOLOGY_HANDLERS = {
    "get_all_node_names":       _handle_get_all_node_names,
    "get_predecessor_nodeobjs": _handle_get_predecessors,
    "get_successor_nodeobjs":   _handle_get_successors,
    "get_all_op_types":         _handle_get_all_op_types,
    "get_global_io_names":      _handle_get_global_io_names,
    "get_nodeobjs_by_op_type":  _handle_get_nodeobjs_by_op_type,
    "get_node_input_shape":     _handle_get_node_input_shape,
    "get_node_output_shape":    _handle_get_node_output_shape,
    "get_node_output_npdtype":    _handle_get_node_output_npdtype,
    "get_output_npdtype_of_nodes":  _handle_get_output_npdtype_of_nodes,
}

# ── 3) Main entrypoint ─────────────────────────────────────────────────────

def call_topology_agent(state: AgentState):
    task   = state["subtasks"][0]
    action = task["action"]

    handler = _TOPOLOGY_HANDLERS.get(action)
    if not handler:
        raise RuntimeError(f"Topology Agent: unsupported action '{action}'")

    # Delegate, and return whatever the handler returns
    return handler(state)
