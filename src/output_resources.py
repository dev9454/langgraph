##################################
# Author: robert.buecs@aptiv.com #
##################################

""" Module defining the generation of outputs resources for the Graph Surgery tool. """

import abc

from src.generic_graphs import Tuple, GraphWrapperBase
from src.parser import Parser


class OutputResourcesBase(metaclass=abc.ABCMeta):

    """ Pure virtual API class defining output generation of informational and visualization resources """

    def __init__(self, psr: Parser, original_graph_descriptor: Tuple[GraphWrapperBase, str], subnet_graph_descriptor: list):

        """ Non-virtual constructor of base class
            - Configures the object for with a pointer to the parser (for all availble input configurations)
            - Configures the object for all the information of the original graph: Tuple[GraphWrapperBase, outfile_path:str]
            - Configures the object for all the information of the subnet graphs: list of Tuple[subnet_name:str, GraphWrapperBase, outfile_path:str]
        """

        self._psr = psr
        self._original_graph_descriptor = original_graph_descriptor
        self._subnet_graph_descriptor = subnet_graph_descriptor

    @abc.abstractmethod
    def generate_output_resources(self, out_basedir: str):
        """ Pure virtual function for generating any project-relevant surgery info related resources to the out_basedir location """
