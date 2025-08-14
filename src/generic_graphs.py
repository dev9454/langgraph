##################################
# Author: robert.buecs@aptiv.com #
##################################

""" Module defining graph-related generic types and classes """

import abc
import os
import sys
from typing import TypeVar, Tuple, List, Union
from enum import Enum
import importlib
import numpy as np

from src.setup_logging import logger

GT = TypeVar('GT')  # Generic graph type
NT = TypeVar('NT')  # Generic graph node type

#############################################################################################################


class TensorLayoutType(Enum):

    """ Enum to describe the default tensor layouts of various formats """

    NHWC = 1
    NCHW = 2

#############################################################################################################


class GraphUtilsBase(metaclass=abc.ABCMeta):

    """ Pure virtual API class defining generic graph utility functions """

    @staticmethod
    @abc.abstractmethod
    def get_global_io_names(graph: GT) -> Tuple[list, list]:
        """ Function to return a list of input node names and a list of output node names to the given ML graph """

    @staticmethod
    @abc.abstractmethod
    def get_all_node_names(graph: GT) -> list:
        """ Function to return a list of node / layer names residing in the ML graph """

    @staticmethod
    @abc.abstractmethod
    def get_nodeobj_by_name(graph: GT, nodename: str) -> NT:
        """ Function to return a node object provided by its name """

    @staticmethod
    @abc.abstractmethod
    def get_nodeobjs_by_op_type(graph: GT, optype: str) -> list:
        """ Function to return a list of node objects which have a certain type given by optype """

    @staticmethod
    @abc.abstractmethod
    def get_predecessor_nodeobjs(graph: GT, nodename: str) -> list:
        """ Function to return a list of node objects which are predecessor to the node given by nodename """

    @staticmethod
    @abc.abstractmethod
    def get_successor_nodeobjs(graph: GT, nodename: str) -> list:
        """ Function to return a list of node objects which are successors to the node given by nodename """

    @staticmethod
    @abc.abstractmethod
    def get_node_output_shape(graph: GT, nodename: str) -> list:
        """ Function to return the output shape list of a node object provided its name """

    @staticmethod
    @abc.abstractmethod
    def get_node_output_npdtype(graph: GT, nodename: str) -> np.dtype:
        """ Function to return the node data type for the provided node specified by nodename """

    @staticmethod
    @abc.abstractmethod
    def get_output_npdtype_of_nodes(graph: GT, nodenames: list) -> list:
        """ Function to return a list of node data types for the provided nodes in an input node names list """

    @staticmethod
    @abc.abstractmethod
    def remove_disconnected_subgraphs(graph: GT) -> GT:
        """ Function to remove disconnected nodes, or even bigger disconnected subgraphs """

#############################################################################################################


class GraphWrapperBase(metaclass=abc.ABCMeta):

    """ Pure virtual API class defining how to generically wrap around graphs """

    def __init__(self, model_abs_path: Union[str, None] = None, graph: Union[GT, None] = None):
        """ Non-virtual base class constructor """
        del model_abs_path
        del graph
        self.__backends: List[GraphBackendBase] = []
        self._graph = None

    @abc.abstractmethod
    def get_graph(self) -> GT:
        """ Pure virtual getter """

    @abc.abstractmethod
    def get_graph_utils(self) -> GraphUtilsBase:
        """ Pure virtual getter """

    @abc.abstractmethod
    def get_default_tensor_layout(self) -> TensorLayoutType:
        """ Pure virtual getter """

    @abc.abstractmethod
    def get_graph_format_id(self) -> str:
        """ Pure virtual getter """

    def perform_custom_graph_optimizations(self, optimizations_list: list):

        """ Pure virtual function for implementing custom graph patches for the internal graph """

        for opt in optimizations_list:

            logger.info("Processing custom optimization pass %s ...", opt)

            # First, check for file existence
            if not os.path.exists(opt):
                logger.error('The specified optimization pass "%s" does not exist!', opt)
                raise RuntimeError

            # Dynamically load module
            logger.debug('... dynamically loading module ... ')
            modspec = importlib.util.spec_from_file_location(name="optpass", location=opt)
            optpass = importlib.util.module_from_spec(modspec)
            sys.modules["optpass"] = optpass
            modspec.loader.exec_module(optpass)

            # Try to locate main function
            logger.debug('... executing module ... ')
            if 'main' not in dir(optpass):
                logger.error('Could not locate main() function!')
                raise RuntimeError

            # Call main function
            ret_graph = optpass.main(self._graph)

            # Check for return types
            assert isinstance(ret_graph, type(self._graph))

            # Update function call arguments that will be passed for the next optimization pass
            self._graph = ret_graph

    @abc.abstractmethod
    def perform_generic_graph_optimizations(self):
        """ Pure virtual function for implementing generic graph patches for the internal graph """

    @abc.abstractmethod
    def save_graph_to_file(self, out_fname: str) -> str:
        """ Pure virtual function for serializing the wrapped ML graph to the output file specified by out_fname.
            As out_fname is without file extension, the function shall return the path to the actually generated file.
        """

    @abc.abstractmethod
    def dissect_graph(self, subnets: dict) -> dict:
        """ Pure virtual function to dissect the wrapped graph, provided a 'subnet' dict with
            keys as subnet names and values as 'subnet_in' and 'subnet_out' list of tensor names.
            Returns a dict with the same keys as the input, but GraphWrapper objects as values. """

    def set_backends(self, backends_lst: list):
        """ Non-virtual function to set the backend converters in form of a list of GraphBackendBase objects """

        self.__backends = backends_lst

    def convert_graph_using_backends(self) -> list:
        """ Non-virtual function to return a list of GraphWrapperBase objects after conversion to the desired format """

        ret_grws = []
        for backend in self.__backends:
            ret_grws.append(backend.convert_graph(self))
        return ret_grws

#############################################################################################################


class GraphBackendBase(metaclass=abc.ABCMeta):

    """ Pure virtual API class defining generic conversion mechanisms between ML graph formats """

    @staticmethod
    @abc.abstractmethod
    def convert_graph(graph_wrapper: GraphWrapperBase) -> GraphWrapperBase:
        """ Static, pure virtual functio to convert a graph using the input GraphWrapperBase object to an output GraphWrapperBase object """
