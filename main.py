# main.py
import logging, onnx
from langgraph.graph import StateGraph, END
from features.models import AgentState
from features.supervisor import supervisor_node
from features.cleaning_agent import call_cleaning_agent
from features.topology_agent import call_topology_agent
from features.subgraph_agent import call_subgraph_agent
from features.router import router

logging.basicConfig(level=logging.INFO)
workflow = StateGraph(AgentState)

# add all nodes
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("cleaning_agent", call_cleaning_agent)
workflow.add_node("topology_agent", call_topology_agent)
workflow.add_node("topology_agent_predecessor_successor", call_topology_agent)
workflow.add_node("subgraph_agent", call_subgraph_agent)
workflow.add_node("router", router)

# wire up edges & conditionals
workflow.set_entry_point("supervisor")
workflow.add_edge("supervisor","router")
workflow.add_conditional_edges(
  "router", lambda s: s["next"],
  {
    "cleaning_agent":"cleaning_agent",
    "topology_agent":"topology_agent",
    "topology_agent_predecessor_successor":"topology_agent_predecessor_successor",
    "subgraph_agent":"subgraph_agent",
    "end":END
  }
)
for node in ("cleaning_agent","topology_agent","topology_agent_predecessor_successor","subgraph_agent"):
    workflow.add_edge(node,"router")

app = workflow.compile()

if __name__=="__main__":
    model = onnx.load("main_graph.onnx")
    init = {
      "input":"Insert the subgraph insert_subgraph_at_input.onnx after tensor input1",
      "chat_history":[],
      "subtasks":[],
      "model_graph": model.graph,
      "output_message":"",
      "node_names":[],
      "predecessor_nodes":[],
      "successor_nodes":[],
      "subgraph":None,
      "task_results":[]
    }
    final = app.invoke(init)
    print("\n".join(final["task_results"]))
