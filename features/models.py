# features/models.py

import onnx
from typing import List, Dict
from langchain_core.messages import BaseMessage
from typing import List, Dict, TypedDict
from pydantic import BaseModel, Field

class AgentState(TypedDict):
    input: str
    chat_history: List[BaseMessage]
    subtasks: List[Dict]
    model_graph: onnx.onnx_ml_pb2.GraphProto
    output_message: str
    node_names: List[str]
    predecessor_nodes: List[str]
    successor_nodes: List[str]
    subgraph: onnx.onnx_ml_pb2.GraphProto
    task_results: List[str]

class Task(BaseModel):
    agent: str
    action: str
    arguments: Dict[str, str]

class TaskDecompositionOutput(BaseModel):
    subtasks: List[Task]
