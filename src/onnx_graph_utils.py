##################################
# Authors:
# robert.buecs@aptiv.com
# keerthi.kiranm@aptiv.com
##################################

""" Module defining the GraphUtilsBase class """

from typing import Tuple, Union
import numpy as np
import onnx
import time
import hashlib
import onnx.onnx_ml_pb2
from src.generic_graphs import GraphUtilsBase
from src.setup_logging import logger
from src.cross_format_factory import CrossFormatFactory
from src.generic_graphs import GraphWrapperBase
from onnx import helper, TensorProto, numpy_helper
import onnx.shape_inference
import onnxruntime as ort
import os

class OnnxGraphUtils(GraphUtilsBase):

    """ Private helper functions """

    @staticmethod
    def _extract_dims(i: onnx.onnx_ml_pb2.ValueInfoProto) -> list:
        """ Helper to extract dimensions within of generic ValueInfoProto objects """

        dims = []
        if hasattr(i, 'type'):
            assert hasattr(i.type, 'tensor_type')
            assert hasattr(i.type.tensor_type, 'shape')
            assert hasattr(i.type.tensor_type.shape, 'dim')
            for d in i.type.tensor_type.shape.dim:
                if d.dim_param:
                    dims.append(d.dim_param)
                elif d.dim_value:
                    dims.append(d.dim_value)
        elif hasattr(i, 'dims'):
            dims = i.dims
        elif hasattr(i, 'raw_data'):
            dims = list(onnx.numpy_helper.to_array(i).shape)
        return dims

    @staticmethod
    def get_shape_helper(graph: onnx.onnx_ml_pb2.GraphProto, name: str) -> list:
        """ Helper to extact shape of graph atributes """

        # Search name in value_info
        for i in graph.value_info:
            if i.name == name:
                return OnnxGraphUtils._extract_dims(i)

        # Search name in initializers
        for i in graph.initializer:
            if i.name == name:
                return OnnxGraphUtils._extract_dims(i)

        # Search name in global inputs
        for i in graph.input:
            if i.name == name:
                return OnnxGraphUtils._extract_dims(i)

        # Search name in global outputs
        for i in graph.output:
            if i.name == name:
                return OnnxGraphUtils._extract_dims(i)

        # Not found anywhere
        return []

    """ ONNX-specific graph utilities implementation """

    @staticmethod
    def get_global_io_names(graph: onnx.onnx_ml_pb2.GraphProto) -> Tuple[list, list]:

        r"""
            ONNX-specific static function to return a list of input node names and a list of output node names to the given ML graph
        Args:
            graph: reference to an input onnx.model.graph object
        Returns:
            Tuple[list, list] with the lists including input node names and a output node names
        """

        input_names = [inp.name for inp in graph.input]
        output_names = [outp.name for outp in graph.output]

        return input_names, output_names

    @staticmethod
    def get_all_node_names(graph: onnx.onnx_ml_pb2.GraphProto) -> list:

        r"""
            ONNX-specific static function to return a list of node / layer names residing in the ML graph
        Args:
            graph: reference to an input onnx.model.graph object
        Returns:
            list including all node names of the input onnx.model.graph object
        """

        ret_nodes = []
        for node in graph.node:
            ret_nodes.append(node.name)
        return ret_nodes

    @staticmethod
    def get_all_op_types(graph: onnx.onnx_ml_pb2.GraphProto) -> list:

        r"""
            ONNX-specific static function to return a list of unique layer types within the provided ML graph
        Args:
            graph: reference to an input onnx.model.graph object
        Returns:
            list including all op types of the input onnx.model.graph object
        """

        ret_nodes = []
        for node in graph.node:
            ret_nodes.append(node.op_type)
        return list(set(ret_nodes))

    @staticmethod
    def get_nodeobj_by_name(graph: onnx.onnx_ml_pb2.GraphProto, nodename: str) -> Union[onnx.onnx_ml_pb2.NodeProto, None]:

        r"""
            ONNX-specific static function to return a node object provided by its name
        Args:
            graph: reference to an input onnx.model.graph object
            nodename: string-encoded name of the requested node
        Returns:
            a reference to the found onnx.model.graph.node object / None if node was not found
        """

        for node in graph.node:
            if node.name == nodename:
                return node
        return None

    @staticmethod
    def get_nodeobjs_by_op_type(graph: onnx.onnx_ml_pb2.GraphProto, optype: str) -> list:

        r"""
            ONNX-specific static function to return a list of node objects which have a certain type given by optype
        Args:
            graph: reference to an input onnx.model.graph object
            optype: string-encoded type of the operator to be searched for
        Returns:
            list including all found onnx.model.graph.node objects with the requested operator type
        """

        ret_nodes = []
        for node in graph.node:
            if node.op_type.upper() == optype.upper():
                ret_nodes.append(node)
        return ret_nodes

    @staticmethod
    def get_predecessor_nodeobjs(graph: onnx.onnx_ml_pb2.GraphProto, nodename: str) -> list:

        r"""
            ONNX-specific static function to return a list of node objects which are predecessor to the node given by nodename
        Args:
            graph: reference to an input onnx.model.graph object
            nodename: string-encoded name of the node of reference
        Returns:
            list including all found onnx.model.graph.node objects which are predecessors of the reference node
        """

        ret_nodes = []
        this_node = OnnxGraphUtils.get_nodeobj_by_name(graph, nodename)

        for inp in this_node.input:
            for node in graph.node:
                for outp in node.output:
                    if outp == inp:
                        ret_nodes.append(node)
        return ret_nodes

    @staticmethod
    def get_successor_nodeobjs(graph: onnx.onnx_ml_pb2.GraphProto, nodename: str) -> list:

        r"""
            ONNX-specific static function to return a list of node objects which are successors to the node given by nodename
        Args:
            graph: reference to an input onnx.model.graph object
            nodename: string-encoded name of the node of reference
        Returns:
            list including all found onnx.model.graph.node objects which are successors of the reference node
        """

        # ret_nodes = []
        # this_node = OnnxGraphUtils.get_nodeobj_by_name(graph, nodename)
        # for outp in this_node.output:
        #     for node in graph.node:
        #         for inp in node.input:
        #             if inp == outp:
        #                 ret_nodes.append(node)
        # return ret_nodes
       # def get_successor_nodeobjs(graph, node_name):
    # Build output_name → list of consuming nodes
        output_to_nodes = {}
        for node in graph.node:
            for input_name in node.input:
                output_to_nodes.setdefault(input_name, []).append(node)

        # Find the target node by name
        target_node = None
        for node in graph.node:
            if node.name == nodename:
                target_node = node
                break

        if target_node is None:
            raise ValueError(f"Node `{nodename}` not found in the graph.")

        successors = []
        for output in target_node.output:
            if output in output_to_nodes:
                successors.extend(output_to_nodes[output])

        return successors

    @staticmethod
    def get_node_input_shape(graph: onnx.onnx_ml_pb2.GraphProto, nodename: str) -> list:

        r"""
            ONNX-specific static function to return the inut shape list of a node object provided its name
        Args:
            graph: reference to an input onnx.model.graph object
            nodename: string-encoded name of the node of reference
        Returns:
            input shape list of the node of reference
        """

        shape_lst = []
        # 1. Check whether the provided name is a node -> locate its input tensor(s) in value_info, fetch shape(s)
        node = OnnxGraphUtils.get_nodeobj_by_name(graph, nodename)
        if node:

            for inp in node.input:
                shape = OnnxGraphUtils.get_shape_helper(graph, inp)
                if shape:
                    shape_lst.append(shape)

        # 2. If the name is a tensor (e.g. global I/O) search in the value_info directly
        else:

            shape = OnnxGraphUtils.get_shape_helper(graph, nodename)
            if shape:
                shape_lst.append(shape)

        return shape_lst

    @staticmethod
    def get_node_output_shape(graph: onnx.onnx_ml_pb2.GraphProto, nodename: str) -> list:

        r"""
            ONNX-specific static function to return the output shape list of a node object provided its name
        Args:
            graph: reference to an input onnx.model.graph object
            nodename: string-encoded name of the node of reference
        Returns:
            output shape list of the node of reference
        """

        shape_lst = []
        # 1. Check whether the provided name is a node -> locate its output tensor(s) in value_info, fetch shape(s)
        node = OnnxGraphUtils.get_nodeobj_by_name(graph, nodename)
        if node:

            for out in node.output:
                shape = OnnxGraphUtils.get_shape_helper(graph, out)
                if shape:
                    shape_lst.append(shape)

        # 2. If the name is a tensor (e.g. global I/O) search in the value_info directly
        else:

            shape = OnnxGraphUtils.get_shape_helper(graph, nodename)
            if shape:
                shape_lst.append(shape)

        return shape_lst

    @staticmethod
    def get_node_output_npdtype(graph: onnx.onnx_ml_pb2.GraphProto, nodename: str) -> np.dtype:

        r"""
            ONNX-specific static function to return the node data type for the provided node specified by nodename
        Args:
            graph: reference to an input onnx.model.graph object
            nodename: string-encoded name of the node of reference
        Returns:
            output numpy data type of the node of reference
        """

        elem_index = 0
        sizes = (np.void, np.float32, np.uint8, np.int8, np.uint16, np.int16, np.int32, np.int64, str, np.bool_,
                 np.float16, np.double, np.uint32, np.uint64, np.complex64, np.complex128, np.float16)
        if len(sizes) != 17:
            logger.error('Internal error: mismatching dtype support!')
            raise RuntimeError

        for i in graph.initializer:
            if i.name == nodename:
                return np.dtype(sizes[i.data_type])

        for elem in graph.value_info:
            if elem.name == nodename:
                elem_index = elem.type.tensor_type.elem_type
                break
        return np.dtype(sizes[elem_index])

    @staticmethod
    def get_output_npdtype_of_nodes(graph: onnx.onnx_ml_pb2.GraphProto, nodenames: list) -> list:

        r"""
            ONNX-specific static function to return a list of node data types for the provided nodes in an input node names list
        Args:
            graph: reference to an input onnx.model.graph object
            nodenames: list of string-encoded names of nodes of reference
        Returns:
            list of output numpy data types of the nodes of reference
        """

        ret_dtypes = []
        for n_name in nodenames:
            ret_dtypes.append(OnnxGraphUtils.get_node_output_npdtype(graph, n_name))
        return ret_dtypes

    @staticmethod
    def remove_disconnected_subgraphs(graph: onnx.onnx_ml_pb2.GraphProto) -> onnx.onnx_ml_pb2.GraphProto:

        r"""
            ONNX-specific static function to remove disconnected nodes, or even bigger disconnected subgraphs
        Args:
            graph: reference to an input onnx.model.graph object
        Returns:
            reference to a manipulated output onnx.model.graph object
        """

        # FIXME: Implement this function
        # TODO: Call cleanup() and toposort() here
        return graph

    @staticmethod
    def clean_graph(
        graph: onnx.onnx_ml_pb2.GraphProto,
    ) -> onnx.onnx_ml_pb2.GraphProto:
        r"""clean_graph.

        cleans the given graph
        Does the following clean ups
        Basically its does tological sort, where most of the clean up will happen.
        But regarding initializers, topological sort is silient, I am mannually
        cleaning it up. Our major aim is to reduce model size;

        Args:
            graph (onnx.onnx_ml_pb2.GraphProto): Input onnx graph object

        Returns:
            onnx.onnx_ml_pb2.GraphProto: cleans the graph object
        """
        graph = OnnxGraphUtils.order_topologically(graph)
        try:
            onnx.checker.check_graph(graph)   
        except onnx.checker.ValidationError as e:
            logger.warning(f"**graph is illegal {str(e)}**")  
        # Collect all input names from all nodes
        used_inputs = set()
        for node in graph.node:
            used_inputs.update(node.input)
        
        # Get names of all initializers
        all_initializer_names = {init.name for init in graph.initializer}
        
        # Find unused initializers
        unused_initializer_names = all_initializer_names - used_inputs
        
        if unused_initializer_names:
            print(f"Removing {len(unused_initializer_names)} unused initializers:")
            for name in unused_initializer_names:
                print(f"  - {name}")
            
            # Create a new list of used initializers
            used_initializers = [
                init for init in graph.initializer 
                if init.name not in unused_initializer_names
            ]
            
            # Clear the current initializers
            graph.ClearField('initializer')
            
            # Add back only the used initializers
            graph.initializer.extend(used_initializers)
        else:
            print("No unused initializers found.")
        try:
            onnx.checker.check_graph(graph)   
        except onnx.checker.ValidationError as e:
            logger.warning(f"**graph is illegal {str(e)}**")  
        return graph
    @staticmethod
    def order_topologically(
        graph: onnx.onnx_ml_pb2.GraphProto,
    ) -> onnx.onnx_ml_pb2.GraphProto:
        r"""order_topologically.

        Sorts a graph topologically

        Args:
            graph (onnx.onnx_ml_pb2.GraphProto): Input onnx graph object

        Returns:
            onnx.onnx_ml_pb2.GraphProto: Topologically sorted graph object
        """
        nodes = list(graph.node)
        while graph.node:
            graph.node.pop()
        while nodes:
            outputs_of_graph_nodes = [o for n in graph.node for o in n.output]
            global_input_names = [gi.name for gi in graph.input]
            initializer_names = [gi.name for gi in graph.initializer]
            available_inputs = (
                outputs_of_graph_nodes + global_input_names + initializer_names
            )
            for i, n in enumerate(nodes):
                # Sometimes in the graph we can have inputs might refer to non-exist nodes or 
                # some inputs optional can be optional or 
                # they can be simply empty strings, so we should not check only in the available_inputs
                if all(ip in available_inputs or not ip for ip in n.input):
                    del nodes[i]
                    graph.node.append(n)
                    break
        return graph
    
    @staticmethod
    def _get_time_stamp_hash_id():
        r"""_get_time_stamp_hash_id.

        converts current stamp as hash id.This function helps in getting unique name when we have duplicates

        Args:
            None

        Returns:
            returns current stamp as hash id. 
        """

        #get current time stamp
        timestamp = time.time()
        timestamp_str = str(timestamp)
        timestamp_bytes = timestamp_str.encode("utf-8")
        hash_object = hashlib.sha256()
        hash_object.update(timestamp_bytes)
        hash_value = hash_object.hexdigest()
        return hash_value
    
    @staticmethod
    def _rename_common_initializer_in_subgraph(graph: onnx.onnx_ml_pb2.GraphProto,subgraph: onnx.onnx_ml_pb2.GraphProto):
        r"""_rename_common_initializer_in_subgraph.

        rename the initilizers in the subgraph which has the same name as the initilizers in the main graph

        Args:
            graph--> main graph where we have to look for common initilizer
            subgraph-->subgraph where we nned to rename initilizer if present in graph

        Returns:
            returns subgraph with renamed initilizers 
        """
        graph_initializer_name = []
        sub_graph_initializer_name = []
        initializer_name_map = {}
        for i,initializer in enumerate(graph.initializer):
            graph_initializer_name.append(initializer.name)
        for i,initializer in enumerate(subgraph.initializer):
            sub_graph_initializer_name.append(initializer.name)
        for i,initializer in enumerate(subgraph.initializer):
            if initializer.name in graph_initializer_name: 
                original_name =  initializer.name  
                new_name = initializer.name + '_'+str(OnnxGraphUtils._get_time_stamp_hash_id())
                initializer_name_map[original_name] = new_name
                initializer.name = new_name
        for node in subgraph.node:
            for i, input_name in enumerate(node.input):
                if input_name in initializer_name_map:
                    node.input[i] = initializer_name_map[input_name]    
        return subgraph   
    @staticmethod
    def _remove_nodes_from_graph(graph: onnx.onnx_ml_pb2.GraphProto,dissected_graph: onnx.onnx_ml_pb2.GraphProto,nodes_to_be_removed:onnx.onnx_ml_pb2.NodeProto):
        r"""_remove_nodes_from_graph.

        remove the nodes of the dissected graph from main graph. Also removes the value info and initilizers corresponding to the nodes

        Args:
            graph--> main graph where we have to look for common initilizer
            dissected_graph-->the graph which is cut from the main graph

        Returns:
            returns main graph after removing the nodes
        """
        #Remove the Value_info of the nodes_to_be_removed from the main graph and 
        #Remove the initilizers of the nodes_to_be _emoved which are not used anywhere else in the main graph and
        #Remove the nodes_to_be_removed
        initializers_in_removed_nodes = set()
        output_tensors_from_removed_nodes = set()
        input_tensors_from_removed_nodes = set()
        for node in nodes_to_be_removed:
            output_tensors_from_removed_nodes.update(node.output)   
            input_tensors_from_removed_nodes.update(node.input)
        tensors_still_in_use = set()
        for node in graph.node:
            if node not in nodes_to_be_removed:  
                tensors_still_in_use.update(node.input)
                tensors_still_in_use.update(node.output)
        graph_io_tensors = set()
        for input_info in graph.input:
            graph_io_tensors.add(input_info.name)
        for output_info in graph.output:
            graph_io_tensors.add(output_info.name)
        for removed_initializer in dissected_graph.initializer:
            for initializer in graph.initializer:
                if initializer.name == removed_initializer.name:
                    initializers_in_removed_nodes.add(removed_initializer.name)                                 
        value_info_to_remove = output_tensors_from_removed_nodes - tensors_still_in_use - graph_io_tensors
        initializers_to_remove = initializers_in_removed_nodes - tensors_still_in_use - graph_io_tensors
        for node in nodes_to_be_removed:
            graph.node.remove(node)
        value_info_to_keep = []
        for value_info in graph.value_info:
            if value_info.name not in value_info_to_remove:
                value_info_to_keep.append(value_info)
            else:
                logger.info(f"Removing value_info for tensor: {value_info.name}")
        del graph.value_info[:]
        graph.value_info.extend(value_info_to_keep)
        initializers_to_keep = []
        for initializer in graph.initializer:
            if initializer.name not in initializers_to_remove:
                initializers_to_keep.append(initializer)
            else:
                logger.info(f"Removing initializer: {initializer.name}")    
        del graph.initializer[:]
        graph.initializer.extend(initializers_to_keep)
        return graph
    @staticmethod
    def _check_input_tensor_shape(graph:onnx.onnx_ml_pb2.GraphProto,subgraph:onnx.onnx_ml_pb2.GraphProto,node:onnx.onnx_ml_pb2.NodeProto,subnet_in:list,subnet_in_count:int):
        r"""_check_input_tensor_shape.

        This function helps in cut the graph at specified position and replaces the give sub graph at that position

        Args:
            graph --> main graph, where we have to cut and replace has to be performed
            subgraph --> sub graph to be replaced in the main graph
            node--> output node from subgraph 
            subnet_in --> starting nodes where the cut of the main graph will start
            subnet_in_count --> track the order of the tensor in subnet_in to ensure node.input's shape checked against correct subnet_in's shape


        Returns:
            returns updated subnet_in_count. 
        """
        for i,ipn in enumerate(node.input): 
            if(OnnxGraphUtils.get_shape_helper(graph,subnet_in[subnet_in_count ]) == OnnxGraphUtils.get_shape_helper(subgraph,node.input[i])):                 
                subnet_in_count += 1
            else:
                logger.error(f"Shape of inputs and outputs of subgraph and Shape of the inputs and out puts of graph not Matching!!!!"
                            f"{ node.input[i]} connecting .... {subnet_in[subnet_in_count]} "
                            f"please reconfiger json correctly")
                raise RuntimeError 
        return subnet_in_count
    @staticmethod
    def _check_output_tensor_shape(graph:onnx.onnx_ml_pb2.GraphProto,subgraph:onnx.onnx_ml_pb2.GraphProto,node:onnx.onnx_ml_pb2.NodeProto,subnet_out:list,subnet_out_count:int):
        r"""_check_output_tensor_shape.

        This function helps in cut the graph at specified position and replaces the give sub graph at that position

        Args:
            graph --> main graph, where we have to cut and replace has to be performed
            subgraph --> sub graph to be replaced in the main graph
            node--> output node from subgraph 
            subnet_out --> ending nodes where the cut of the main graph will end
            subnet_out_count --> track the order of the tensor in subnet_out to ensure node.output's shape checked against correct subnet_out's shape


        Returns:
            returns updated subnet_out_count. 
        """
        for j,opn in enumerate(node.output):
            if(OnnxGraphUtils.get_shape_helper(graph,subnet_out[subnet_out_count]) == OnnxGraphUtils.get_shape_helper(subgraph,node.output[j])): 
                subnet_out_count += 1
            else:
                logger.error(f"Shape of inputs and outputs of subgraph and Shape of the inputs and out puts of graph not Matching!!!!"
                            f"{ node.output[j]} connecting .... {subnet_out[subnet_out_count]} "
                            f"please reconfiger json correctly")
                raise RuntimeError
        return subnet_out_count
    @staticmethod
    def _validate_shape_compatability(graph:onnx.onnx_ml_pb2.GraphProto,subgraph:onnx.onnx_ml_pb2.GraphProto,subnet_in:list,subnet_out:list):
        r"""_validate_shape_compatability.

        This function helps in validating the shape of tensors 

        Args:
            graph --> main graph, where we have to cut and replace or insert has to be performed
            subgraph --> sub graph to be replaced or inserted in the main graph
            subnet_in --> starting nodes where the cut or insert of the main graph will start
            subnet_out --> ending nodes where the cut or insertt of the main graph will end


        Returns:
            returns shape validity flag. 
        """
        sub_graph_nodes = subgraph.node
        input_node,output_node = OnnxGraphUtils.get_global_io_names(subgraph)
        subnet_in_count = 0
        subnet_out_count = 0
        for node in sub_graph_nodes:
            if node.input[0] in input_node:
                subnet_in_count = OnnxGraphUtils._check_input_tensor_shape(graph,subgraph,node,subnet_in,subnet_in_count)   
            if node.output[0] in output_node:
                subnet_out_count = OnnxGraphUtils._check_output_tensor_shape(graph,subgraph,node,subnet_out,subnet_out_count)
        return True
    @staticmethod
    def _validate_shape_compatability_for_insertion_at_output(graph:onnx.onnx_ml_pb2.GraphProto,subgraph:onnx.onnx_ml_pb2.GraphProto,insertion_tensors:list,):
        r"""_validate_shape_compatability_for_insertion_at_output.

        This function helps in validating the shape of tensors when insertion take place at output
        
        Args:
            graph --> main graph, where we have to cut and replace or insert has to be performed
            subgraph --> sub graph to be replaced or inserted in the main graph
            insertion_tensors --> output tensors at which insertion take place


        Returns:
            returns shape validity flag. 
        """
        sub_graph_nodes = subgraph.node
        input_node,output_node = OnnxGraphUtils.get_global_io_names(subgraph)
        subnet_in_count = 0
        for node in sub_graph_nodes:
            if node.input[0] in input_node:
                subnet_in_count = OnnxGraphUtils._check_input_tensor_shape(graph,subgraph,node,insertion_tensors,subnet_in_count)   
        return True

    @staticmethod
    def _map_output_from_inserted_graph(graph: onnx.onnx_ml_pb2.GraphProto,output_node:list,insertion_tensors:list):
        r"""map_output_from_inserted_graph.

        This function helps to maap the output from the inserted graph's output tensor

        Args:
            graph --> main graph, where we have to perform the ouput mappping
            output_node --> outpput tensors of the inserting subgraph
            insertion_tensors --> tensor at which insertion will take place

        Returns:
            returns inserted graph. 
        """
        subgraph_out_in_main_graph =[]
        for node in graph.node:
            for subgraph_out in output_node:
                if subgraph_out in node.output:
                    subgraph_out_in_main_graph.append(subgraph_out)
                    
        for i, output in enumerate(graph.output):
            for j in (0,len(insertion_tensors)-1):
                if output.name == insertion_tensors[j]:
                    output.name = subgraph_out_in_main_graph[j]
        return graph

               
    @staticmethod
    def cut_and_replace(graph: onnx.onnx_ml_pb2.GraphProto,subgraph: onnx.onnx_ml_pb2.GraphProto,subnet_in:list,subnet_out:list):
        r"""cut_and_replace.

        This function helps in cut the graph at specified position and replaces the give sub graph at that position

        Args:
            graph --> main graph, where we have to cut and replace has to be performed
            subgraph --> sub graph to be replaced in the main graph
            subnet_in --> starting nodes where the cut of the main graph will start
            subnet_out --> ending nodes where the cut of the main graph will end

        Returns:
            returns replaced graph. 
        """
        try:
            onnx.checker.check_graph(graph)   
        except onnx.checker.ValidationError as e:
            logger.warning(f"**graph is illegal {str(e)}**")   
        try:
            onnx.checker.check_graph(subgraph)   
        except onnx.checker.ValidationError as e:
            logger.warning(f"**subgraph is illegal {str(e)}**")
        OnnxGraphUtils.order_topologically(graph)
        OnnxGraphUtils.order_topologically(subgraph)
        input_node,output_node = OnnxGraphUtils.get_global_io_names(subgraph)
        length_check = False
        shape_check = False
        sub_graph_nodes = subgraph.node
        if((len(subnet_in)==len(input_node)) and (len(subnet_out) == len(output_node))): 
            length_check = True
        else:            
            logger.error("Number of inputs and outputs of subgraph should" \
            " match with start node outputs and end node inputs respectively...prepare the graph and choose nodes from main graph correctly")
            raise RuntimeError   
        shape_check = OnnxGraphUtils._validate_shape_compatability(graph,subgraph,subnet_in,subnet_out)  
        if((length_check == True) and (shape_check == True)):  
            #Suffix hash value to the initializers  in subgraph that has the same name as in main graph 
            subgraph = OnnxGraphUtils._rename_common_initializer_in_subgraph(graph,subgraph)
            #Dissect the graph from subnet_in to subnet_out from main graph
            cut_spec = {"cut_spec":{"subnet_in" : subnet_in, "subnet_out" : subnet_out}}
            graph_wrapper = CrossFormatFactory.build_graph_wrapper(graph)
            try:
                dissected_subnet = graph_wrapper.dissect_graph(cut_spec)
            except KeyError as e:
                logger.error(f"Given subnet_in or subnet_out is invalid {str(e)}")
                raise RuntimeError
            dissected_graph_wrapper = dissected_subnet.get("cut_spec")
            nodes_to_be_removed = dissected_graph_wrapper._graph.node
            graph = OnnxGraphUtils._remove_nodes_from_graph(graph,dissected_graph_wrapper._graph,nodes_to_be_removed)           
            graph.value_info.extend(subgraph.value_info)
            graph.initializer.extend(subgraph.initializer)                
            sub_graph_nodes = subgraph.node
            input_connection = 0
            output_connection = 0
            for node in sub_graph_nodes:
                #when single node in the subgraph
                if (node.input == input_node and node.output == output_node):                    
                    for i,ipn in enumerate(input_node):
                        node.input[i] = subnet_in[i]      
                    for j,opn in enumerate(output_node):
                        node.output[j] = subnet_out[j] 
                    graph.node.append(node)
                #when more than one nodes in the subgraph
                else:  
                    if ((node.input[0] not in input_node) and (node.output[0] not in output_node)):
                        graph.node.append(node)
                    if node.input[0] in input_node:
                        for i,ipn in enumerate(node.input): 
                            #when one input node has more than one input tensor, input_connection make sure that 
                            #node.inputs are connected in proper order to corresponding subnet_in
                            node.input[i] = subnet_in[input_connection]
                            input_connection += 1
                        graph.node.append(node)
                    if node.output[0] in output_node:
                        for j,opn in enumerate(node.output):
                            #when one output node has more than one output tensor, output_connection make sure that 
                            #node.inputs are connected in proper order to corresponding subnet_out
                            node.output[j] = subnet_out[output_connection]
                            output_connection += 1
                        graph.node.append(node) 
            OnnxGraphUtils.order_topologically(graph)
            try:
                onnx.checker.check_graph(graph) 
            except onnx.checker.ValidationError as e:
                logger.warning(f"**graph is illegal {str(e)}**")
                #raise RuntimeError
            graph = OnnxGraphUtils._rename_common_node_name(graph)  
            return graph   
    @staticmethod
    def _insert_anywhere(graph: onnx.onnx_ml_pb2.GraphProto,subgraph: onnx.onnx_ml_pb2.GraphProto,insertion_tensors:list,next_nodes:list):
        r"""_insert_anywhere.

        This function helps to insert a subgraph at input tensor or in the
        middle tensor anywhere in the graph

        Args:
            graph --> main graph, where we have to perform the insertion
            subgraph --> sub graph to be inserted in the main graph
            insertion_tensors --> tensor at which insertion will take place
            next_nodes --> nodes to which insertion_tensors flowing in

        Returns:
            returns inserted graph. 
        """
        subgraph = OnnxGraphUtils._rename_common_initializer_in_subgraph(graph,subgraph) 
        sub_graph_nodes = subgraph.node
        input_connection = 0
        next_node_tracker_in_main_graph = 0
        input_node,output_node = OnnxGraphUtils.get_global_io_names(subgraph)
        for node in sub_graph_nodes:
            #when single node in the subgraph
            if (node.input == input_node and node.output == output_node):                    
                for i,ipn in enumerate(input_node):
                    node.input[i] = insertion_tensors[i]#signals[i]                          
                main_graph_node = OnnxGraphUtils.get_nodeobj_by_name(graph,next_nodes[next_node_tracker_in_main_graph].name)    
                for j,opn in enumerate(node.output):
                    main_graph_node.input[j] = node.output[j]         
                next_node_tracker_in_main_graph += 1                        
                graph.node.append(node)
            #when more than one nodes in the subgraph
            else:                    
                if ((node.input[0] not in input_node) and (node.output[0] not in output_node)):
                    graph.node.append(node)
                if node.input[0] in input_node:
                    for i,ipn in enumerate(node.input): 
                        node.input[i] = insertion_tensors[input_connection]#signals[input_connection]
                        input_connection += 1    
                    graph.node.append(node)
                if node.output[0] in output_node:
                    main_graph_node = OnnxGraphUtils.get_nodeobj_by_name(graph,next_nodes[next_node_tracker_in_main_graph].name)    
                    for j,opn in enumerate(node.output):
                        main_graph_node.input[j] = node.output[j]         
                    next_node_tracker_in_main_graph += 1
                    graph.node.append(node) 
        return graph
            
    @staticmethod
    def _insert_at_output(graph: onnx.onnx_ml_pb2.GraphProto,subgraph: onnx.onnx_ml_pb2.GraphProto,insertion_tensors:list):
        r"""_insert_at_output.

        This function helps to insert a subgraph at output tensor in the main graph

        Args:
            graph --> main graph, where we have to perform the insertion
            subgraph --> sub graph to be inserted in the main graph
            insertion_tensors --> tensor at which insertion will take place
        Returns:
            returns inserted graph. 
        """
        sub_graph_nodes = subgraph.node
        input_connection = 0
        input_node,output_node = OnnxGraphUtils.get_global_io_names(subgraph)
        for i,node in enumerate(sub_graph_nodes):
            #when single node in the subgraph
            if (node.input == input_node and node.output == output_node): 
                for i,ipn in enumerate(input_node):              
                    node.input[i] = insertion_tensors[input_connection]#signals[i]                     
                graph.node.append(node)
            #when more than one nodes in the subgraph
            else:  
                if ((node.input[0] not in input_node)and (node.output[0] not in output_node)):
                    graph.node.append(node)
                if node.input[0] in input_node:                  
                    for i,ipn in enumerate(node.input): 
                        node.input[i] = insertion_tensors[input_connection]#signals[input_connection]
                        input_connection += 1    
                    graph.node.append(node)
                if node.output[0] in output_node:                       
                    graph.node.append(node) 
        #After inserting the subgraph at the output, 
        #the final output of the graph is mapped to last node of the inserted graph                        
        graph = OnnxGraphUtils._map_output_from_inserted_graph(graph,output_node,insertion_tensors)
        return graph
         
    @staticmethod
    def insert_subgraph(graph: onnx.onnx_ml_pb2.GraphProto,subgraph: onnx.onnx_ml_pb2.GraphProto,insertion_tensors:list):
        r"""insert_subgraph.

        This function helps to insert a subgraph at specified tensor in the main graph

        Args:
            graph --> main graph, where we have to perform the insertion
            subgraph --> sub graph to be inserted in the main graph
            insertion_tensors --> tensor at which insertion will take place

        Returns:
            returns inserted graph. 
        """
        try:
            onnx.checker.check_graph(graph)   
        except onnx.checker.ValidationError as e:
            logger.warning(f"**graph is illegal {str(e)}**")   
        try:
            onnx.checker.check_graph(subgraph)   
        except onnx.checker.ValidationError as e:
            logger.warning(f"**subgraph is illegal {str(e)}**")
        OnnxGraphUtils.order_topologically(graph)
        OnnxGraphUtils.order_topologically(subgraph)
        input_node,output_node = OnnxGraphUtils.get_global_io_names(subgraph)
        length_check = False
        shape_check = False
        #to chech the corner case where graph inserted at ouput
        insertion_at_output = False
        next_nodes = []         
        for node in graph.node:
            for tensor in insertion_tensors: 
                if tensor in node.input:
                    next_nodes.append(node)   
        if(len(next_nodes) == 0):
            insertion_at_output = True   
        if(insertion_at_output == False):  
            shape_check = OnnxGraphUtils._validate_shape_compatability(graph,subgraph,insertion_tensors,insertion_tensors)  
            if((len(insertion_tensors)==len(input_node)) and (len(insertion_tensors) == len(output_node))): 
                length_check = True
            else:            
                logger.error("Number of inputs and outputs of subgraph should" \
                " match with outputs of the node after which it is inserting...prepare the graph and choose nodes from main graph correctly")
                raise RuntimeError   
        else:
            shape_check = OnnxGraphUtils._validate_shape_compatability_for_insertion_at_output(graph,subgraph,insertion_tensors)
            if(len(insertion_tensors)==len(input_node)): 
                length_check = True
            else:            
                logger.error("Number of inputs and outputs of subgraph should" \
                " match with outputs of the node after which it is inserting...prepare the graph and choose nodes from main graph correctly")
                raise RuntimeError 
        if((length_check == True) and (shape_check == True) and (insertion_at_output  == False)):  
            graph = OnnxGraphUtils._insert_anywhere(graph,subgraph,insertion_tensors,next_nodes)
            graph.value_info.extend(subgraph.value_info)
            graph.initializer.extend(subgraph.initializer)
            OnnxGraphUtils.order_topologically(graph)
            try:
                onnx.checker.check_graph(graph) 
            except onnx.checker.ValidationError as e:
                logger.error("Inserted graph is illegal")
                raise RuntimeError
            graph = OnnxGraphUtils._rename_common_node_name(graph)  
            return graph   
        
        elif((length_check == True) and (shape_check == True) and (insertion_at_output == True)):
            graph = OnnxGraphUtils._insert_at_output(graph,subgraph,insertion_tensors)            
            graph.value_info.extend(subgraph.value_info)
            graph.initializer.extend(subgraph.initializer)
            OnnxGraphUtils.order_topologically(graph)   
            try:
                onnx.checker.check_graph(graph) 
            except onnx.checker.ValidationError as e:
                logger.error("Inserted graph is illegal")
                raise RuntimeError  
            graph = OnnxGraphUtils._rename_common_node_name(graph)  
            return graph
        else:
            logger.error("Number of inputs and outputs of subgraph should" \
            " match with outputs of the node after which it is inserting...prepare the graph and choose nodes from main graph correctly")
            raise RuntimeError   
        
    @staticmethod
    def _rename_common_node_name(graph: onnx.onnx_ml_pb2.GraphProto):
        r"""rename_common_node_name.

        This function helps to rename the node name if it repeats in the graph

        Args:
            graph --> main graph, where we have to rename the node

        Returns:
            returns the renamed graph. 
        """
        node_name_list = []
        node_name_non_repeated = set()
        duplicate = []
        node_name_map = []
        for node in graph.node:
            node_name_list.append(node.name)
            input_name =  node.input 
            node_name_map.append((node.name,input_name))
        for i in node_name_list:
            if i in node_name_non_repeated:
                duplicate.append(i)
            else:
                node_name_non_repeated.add(i)               
        for i,node in enumerate(graph.node):
            if (node.name in duplicate):
                for j,item in enumerate(node_name_map):
                    if(node.input == item[1]):
                        new_name = node.name + '_'+str(OnnxGraphUtils._get_time_stamp_hash_id())
                        node.name = new_name
        return graph
