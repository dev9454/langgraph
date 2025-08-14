####################################
# Author: keerthi.kiranm@aptiv.com #
#         robert.buecs@aptiv.com   #
####################################

""" Module defining the OnnxGraphWrapper class """

from typing import Tuple, Union
import os
import copy
from collections import OrderedDict
import onnxruntime
import onnx

from src.setup_logging import logger
from src.generic_graphs import GraphWrapperBase, TensorLayoutType
from src.onnx.onnx_graph_utils import OnnxGraphUtils
from src.onnx.onnx_extractor import OnnxExtractor


class OnnxGraphWrapper(GraphWrapperBase):

    """ ONNX-specific graph wrapper implementation """

    def __init__(self, model_abs_path: Union[str, None] = None, graph: Union[onnx.onnx_ml_pb2.GraphProto, None] = None, meta: Union[dict, None] = None):

        r"""
            Class constructor
        Args:
            model_abs_path (optional): string-encoded absolute path to input model
            graph (optional): reference to an onnx.model.graph object for which a wrapper is requested to be built
            meta (optional): dictionary containing model meta data to be filled in
        """

        super().__init__(self)
        # Support different means of construction
        self._meta :dict = {}
        if model_abs_path and not graph:
            self._graph, self._meta = OnnxGraphWrapper.__load_model_from_file(model_abs_path)
        elif graph and not model_abs_path:
            self._graph = graph.__deepcopy__()
        else:
            logger.error('The invoked constructor parameters for the OnnxGraphWrapper are not supported in this form!')
            raise RuntimeError

        if meta:
            self._meta = meta

        self.__utils = OnnxGraphUtils()

    @staticmethod
    def __load_model_from_file(model_abs_path: str) -> Tuple[onnx.onnx_ml_pb2.GraphProto, dict]:

        r"""
            A Private static helper function to load an ONNX model from disk,
            provide back graph and meta data in form of a dictionary.
        Args:
            model_abs_path: string-encoded absolute path to input model
        Returns:
            Tuple of onnx.model.graph and a dictionary containing model meta data
        """

        logger.info("Loading model %s ... ", os.path.basename(model_abs_path))
        model = onnx.load(model_abs_path)

        try:
            model_w_shapes = onnx.shape_inference.infer_shapes(model)
            model = model_w_shapes
        except Exception as exc:
            logger.warning(exc)
        graph = model.graph

        # Extract meta information
        meta = {}
        attr_lst = ["doc_string",
                    "domain",
                    "ir_version",
                    "opset_import",
                    "opset_imports",
                    "metadata_props"
                    "model_version",
                    "producer_name",
                    "producer_version"]

        for attr in attr_lst:
            if hasattr(model, attr):
                meta[attr] = model.__getattribute__(attr)

        logger.debug("Extracted the following model meta information: \n%s ", "\t\n".join("{!r}: {!r},".format(k, v) for k, v in meta.items()))
        return graph, meta

    def __fill_in_model_meta_information(self, model: onnx.onnx_ml_pb2.ModelProto) -> onnx.onnx_ml_pb2.ModelProto:

        r"""
            A private helper function to fill in model meta data of an ONNX model.
        Args:
            model: a reference to an input onnx.model object
        Returns:
            a reference to a manipulated onnx.model object
        """

        if hasattr(self, '_meta') and self._meta:
            for meta_attr, val in self._meta.items():
                try:
                    model.__setattr__(meta_attr, val)

                except AttributeError as attr_err:
                    # Re-try with repeated attribute assignment
                    try:
                        while len(model.__getattribute__(meta_attr)) != 0:
                            model.__getattribute__(meta_attr).pop()
                        model.__getattribute__(meta_attr).extend(val)
                    except Exception as exc:
                        logger.error(attr_err)
                        logger.error(exc)
                        raise RuntimeError from exc
        return model

    def get_graph(self) -> onnx.onnx_ml_pb2.GraphProto:

        r"""
            Getter function to provide access to wrapped graph.
            Warning: the object is provided back using a deep copy!
        Returns:
            reference to a onnx.model.graph object
        """

        return self._graph.__deepcopy__()

    def get_graph_utils(self) -> OnnxGraphUtils:

        r"""
            Getter returning a static OnnxGraphUtils helper class
        Returns:
            reference to a static OnnxGraphUtils object
        """

        return self.__utils

    def get_default_tensor_layout(self) -> TensorLayoutType:

        r"""
            Return default ONNX data layout: NHWC
        Returns:
            TensorLayoutType enum value
        """

        return TensorLayoutType.NCHW

    def get_graph_format_id(self) -> str:

        r"""
            Return graph format name
        Returns:
            String-encoded graph format specifier
        """

        return "ONNX"

    def perform_generic_graph_optimizations(self):

        r"""
            Function to invoke ONNX-specific implementation of generic graph optimizations on the wrapped graph
        """

        # FIXME: in onnx 1.10.1 make_model(...) is buggy. Hence we replicate it's functionality w.r.t. the meta information.
        model = onnx.helper.make_model(self._graph)
        model = self.__fill_in_model_meta_information(model)

        opt_model_ptr = model

        # Create and set ORT session options
        sess_opt = onnxruntime.SessionOptions()

        # Control ORT warnings depending on our logging level
        if logger.level == 10:  # Debug
            sess_opt.log_severity_level = 0  # VERBOSE
        else:
            sess_opt.log_severity_level = 4  # FATAL

        # Apply ONNX-Runtime optimizations
        sess_opt.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
        op_fname = "temp_optimized.onnx"
        sess_opt.optimized_model_filepath = op_fname
        try:
            _ = onnxruntime.InferenceSession(opt_model_ptr.SerializeToString(), sess_opt)
            assert os.path.exists(op_fname) and os.path.isfile(op_fname)
            opt_model_ptr = onnx.load_model(op_fname)
            os.remove(op_fname)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning('Could not perform generic optimizations on the current model using the ONNX Runtime.')
            logger.debug('Reason: \n %s', str(exc))

        # Check & finalize model using shape inference, save it internally
        opt_model_ptr = onnx.shape_inference.infer_shapes(opt_model_ptr)
        self._graph = opt_model_ptr.graph

    def save_graph_to_file(self, out_fname: str) -> str:

        r"""
            Save wrapped ONNX graph to disk
        Args:
            out_fname: string-encoded path to the requested target output file (without type extension)
        Returns:
            string-encoded path to the actually saved output file ({out_fname}.onnx)
        """

        out_fname += ".onnx"

        try:
            os.remove(out_fname)
        except OSError:
            pass

        # Re-assemble the model from it's graph, load the original meta information (if available)
        # FIXME: in onnx 1.10.1 make_model(...) is buggy. Hence we replicate it's functionality w.r.t. the meta information.
        model = onnx.helper.make_model(self._graph)
        model = self.__fill_in_model_meta_information(model)

        # Serialize model as an onnx protobuf
        onnx.save(model, out_fname)
        logger.info("Saved ONNX protobuf: %s", out_fname)
        return out_fname

    def dissect_graph(self, subnets: dict) -> OrderedDict:

        r"""
            ONNX-specific dissector function
        Args:
            subnets: dict with subnet names as keys 'subnet_in' and 'subnet_out' list of tensor names as values
        Returns:
            ordered dict with the same keys as the input, but ONNXGraphWrapper objects as values
        """

        ret_graph_dict = OrderedDict(copy.deepcopy(subnets))
        for key, val in ret_graph_dict.items():
            extractor = OnnxExtractor(self._graph)
            logger.info("Dissecting subnet %s ...", key)
            operated_graph = extractor.extract_graph(val.get('subnet_in'), val.get('subnet_out'))
            ret_graph_dict[key] = OnnxGraphWrapper(graph=operated_graph, meta=self._meta)
        return ret_graph_dict
