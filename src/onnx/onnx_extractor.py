# SPDX-License-Identifier: Apache-2.0
from typing import List, Tuple, Text
from itertools import chain

import onnx.helper
import onnx.shape_inference

from onnx import ModelProto, NodeProto, TensorProto, ValueInfoProto


class OnnxExtractor:
    def __init__(self, graph):
        self.graph = graph
        self.wmap = self._build_name2obj_dict(self.graph.initializer)
        self.vimap = self._build_name2obj_dict(self.graph.value_info)

    @staticmethod
    def _build_name2obj_dict(objs):  # type: ignore
        return {obj.name: obj for obj in objs}

    def _collect_new_io_core(self, original_io, io_names_to_extract):  # type: ignore
        io_names_to_extract = [name for name in io_names_to_extract if name]
        original_io_map = self._build_name2obj_dict(original_io)
        original_io_names = set(original_io_map.keys())
        s_io_names_to_extract = set(io_names_to_extract)
        io_names_to_keep = s_io_names_to_extract & original_io_names
        new_io_names_to_add = s_io_names_to_extract - original_io_names

        new_io_tensors = []
        for name in io_names_to_keep:
            new_io_tensors.append(original_io_map[name])
        for name in new_io_names_to_add:
            # activation become input or output
            new_io_tensors.append(self.vimap[name])

        # adjust sequence
        new_io_tensors_map = self._build_name2obj_dict(new_io_tensors)
        return [new_io_tensors_map[name] for name in io_names_to_extract]

    def _collect_new_inputs(self, names):  # type: (List[Text]) -> List[ValueInfoProto]
        # type: ignore
        return self._collect_new_io_core(chain(self.graph.input, self.graph.output), names)

    def _collect_new_outputs(self, names):  # type: (List[Text]) -> List[ValueInfoProto]
        # type: ignore
        return self._collect_new_io_core(self.graph.output, names)

    def _dfs_search_reachable_nodes(
                self,
                node_output_name,  # type: Text
                graph_input_names,  # type: List[Text]
                reachable_nodes,  # type: List[NodeProto]
            ):  # type: (...) -> None
                if node_output_name in graph_input_names:
                    return
                stack = [node for node in self.graph.node if node_output_name in node.output]
                while stack:
                    node = stack.pop()
                    if node in reachable_nodes:
                        continue
                    reachable_nodes.append(node)
                    for name in node.input:
                        if name in graph_input_names:
                            continue
                        stack += [n for n in self.graph.node if name in n.output]

    def _collect_reachable_nodes(
            self,
            input_names,  # type: List[Text]
            output_names,  # type: List[Text]
    ):  # type: (...) -> List[NodeProto]
        reachable_nodes = []  # type: ignore
        for name in output_names:
            self._dfs_search_reachable_nodes(
                name, input_names, reachable_nodes)
        # needs to be topology sorted.
        nodes = [n for n in self.graph.node if n in reachable_nodes]
        return nodes

    def _collect_reachable_tensors(
            self,
            nodes,  # type: List[NodeProto]
    ):  # type: (...) -> Tuple[List[TensorProto], List[ValueInfoProto]]
        all_tensors_name = set()
        for node in nodes:
            for name in node.input:
                all_tensors_name.add(name)
            for name in node.output:
                all_tensors_name.add(name)
            for attribute in node.attribute:
                # Check for subgraphs
                if attribute.type == 5:
                    for subgraph_node in attribute.g.node:
                        for name in subgraph_node.input:
                            all_tensors_name.add(name)
                        for name in subgraph_node.output:
                            all_tensors_name.add(name)

        initializer = [self.wmap[t]
                       for t in self.wmap.keys() if t in all_tensors_name]
        value_info = [self.vimap[t]
                      for t in self.vimap.keys() if t in all_tensors_name]
        assert len(self.graph.sparse_initializer) == 0
        assert len(self.graph.quantization_annotation) == 0
        return (initializer, value_info)

    def _make_graph(
            self,
            nodes,  # type: List[NodeProto]
            inputs,  # type: List[ValueInfoProto]
            outputs,  # type: List[ValueInfoProto]
            initializer,  # type: List[TensorProto]
            value_info  # type: List[ValueInfoProto]
    ):  # type: (...) -> ModelProto
        name = 'Extracted from {' + self.graph.name + '}'
        graph = onnx.helper.make_graph(
            nodes, name, inputs, outputs, initializer=initializer, value_info=value_info)

        return graph

    def extract_graph(
            self,
            input_names,  # type: List[Text]
            output_names,  # type: List[Text]
    ):  # type: (...) -> ModelProto
        inputs = self._collect_new_inputs(input_names)
        outputs = self._collect_new_outputs(output_names)
        nodes = self._collect_reachable_nodes(input_names, output_names)
        initializer, value_info = self._collect_reachable_tensors(nodes)
        graph = self._make_graph(
            nodes, inputs, outputs, initializer, value_info)

        return graph
