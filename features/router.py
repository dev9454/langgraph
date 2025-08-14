# features/router.py

import logging
from langgraph.graph import END
from .models import AgentState  # or adjust if you moved the models

logger = logging.getLogger(__name__)

def router(state: AgentState):
    """
    Inspect state['subtasks'][0]['agent'] and route to the next node.
    """
    if not state.get("subtasks"):
        logger.info("Router: no tasks, ending.")
        return {"next": "end"}

    next_task = state["subtasks"][0]
    agent_name = next_task["agent"]
    logger.info(f"Router: next_task.agent = {agent_name!r}")

    if agent_name == "Cleaning Agent":
        return {"next": "cleaning_agent"}
    elif agent_name == "Topology Agent":
        action = next_task.get("action", "")
        if action == "get_all_node_names":
            return {"next": "topology_agent"}
        else:
            return {"next": "topology_agent_predecessor_successor"}
    elif "subgraph" in agent_name.lower():
        return {"next": "subgraph_agent"}

    logger.info("Router: unknown agent, ending.")
    return {"next": "end"}
