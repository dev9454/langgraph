##################################
# Author: robert.buecs@aptiv.com #
##################################

""" Module defining the CrossFormatFactory class """

import os
import onnx
import onnx.onnx_ml_pb2

from src.setup_logging import logger
from src.parser import Parser
from src.generic_graphs import Tuple, GraphWrapperBase
from src.output_resources import OutputResourcesBase

class CrossFormatFactory:

    """ Class definition to create any supported wrappers for requested input models """
    
    @staticmethod
    def build_graph_wrapper(model_path: str) -> GraphWrapperBase:

        r"""
        Builder function which returns a readily built GraphWrapper for the requested input model.
        The specific type of the GraphWrapper object will be decied on the type of the input model.

        Args:
            model_path: path to the input model
        Returns:
            a reference to the built GraphWrapper object
        """

        frontend = None
        if isinstance(model_path,str):
            if model_path.endswith('.onnx'):
                from src.onnx.onnx_graph_wrapper import OnnxGraphWrapper
                frontend = OnnxGraphWrapper(model_abs_path=model_path)
            else:
                logger.error('The requested model type/format "%s" is currently not supported.', os.path.splitext(model_path)[1])
                raise NotImplementedError
        elif isinstance(model_path,onnx.onnx_ml_pb2.GraphProto):
            from src.onnx.onnx_graph_wrapper import OnnxGraphWrapper
            frontend = OnnxGraphWrapper(graph=model_path)
        else:
            logger.error('Unsupported input format')
            raise TypeError("Input muts be either an onnx file or ONNX Grapgh object")

        return frontend
    

    @staticmethod
    def build_graph_backends(frontend_gw: GraphWrapperBase, backend_formats: list) -> list:

        r"""
        Returns readily built graph backend objects for the input graph wrapper using the requested backend_formats
        Returns None in the list if the frontend == backend format

        Args:
            frontend_gw:     reference to the fronted GraphWrapperBase object
            backend_formats: list of requested output formats
        Returns:
            list of GraphBackendBase object references / None (if the requested frontent-backend combination is not supported)
        """

        if not isinstance(frontend_gw, GraphWrapperBase):
            logger.error('The frontend must be provided as a graph wrapper object!')
            raise RuntimeError

        if not backend_formats:
            return [None]

        if not isinstance(backend_formats, list):
            logger.error('The backend formats must be provided as a list of strings!')
            raise RuntimeError

        backends_lst: list = []

        # Frontend: ONNX
        if frontend_gw.get_graph_format_id() == "ONNX":

            for be_fmt in backend_formats:
                backend = None

                # Backend: ONNX
                if be_fmt == frontend_gw.get_graph_format_id():
                    pass

                # Other backends
                else:
                    logger.error('The requested backend type "%s" for frontend "%s" is currently not supported.', be_fmt, type(frontend_gw))
                    raise NotImplementedError

                backends_lst.append(backend)

        # Other frontends
        else:
            logger.error('The requested frontend type "%s" is currently not supported.', type(frontend_gw))
            raise NotImplementedError

        # Filter possible duplicates in list
        backends_lst = list(dict.fromkeys(backends_lst))
        return backends_lst

    @staticmethod
    def build_output_resource_generator(filegen_style: str,
                                        psr: Parser,
                                        original_graph_descriptor: Tuple[GraphWrapperBase, str],
                                        subnet_graph_descriptor: list) -> OutputResourcesBase:

        r"""
            Static method to build the user-specified output resource generator object
        Args:
            filegen_style: string-encoded output generation style (defined in the 'output_filegen_style' field of the cutspec *.json file)
            psr: reference to a Parser object
            original_graph_descriptor: tuple containing a reference to the GraphWrapperBase object of the original input graph
                                       and a string-encoded path pointing to the corresponding model file
            subnet_graph_descriptor: a list of tuples; each element containing a reference to the GraphWrapperBase object of a subnet graph
                                     and a string-encoded path pointing to the corresponding model file
        Returns:
            reference to the built OutputResourcesBase object
        """

        if "E2E" in filegen_style:
            from src.resources.e2e_output_resources import E2EOutputResources
            return E2EOutputResources(psr, original_graph_descriptor, subnet_graph_descriptor)

        logger.error('The requested output resource generator type "%s" is currently not supported.', filegen_style)
        raise NotImplementedError
