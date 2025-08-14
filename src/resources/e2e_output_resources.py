##################################
# Author: robert.buecs@aptiv.com #
##################################

""" Module for visualization outputs for the Graph Surgery tool as required by the E2E project. """

import os
import json
import shutil
from typing import Any
from copy import deepcopy
from collections import OrderedDict
from graphviz import Digraph

from src.setup_logging import logger
from src.output_resources import OutputResourcesBase
from src.generic_graphs import TensorLayoutType


class E2EOutputResources(OutputResourcesBase):

    """ Class defining output generation of informational and visualization resources as required by the E2E project """

    def _generate_interface_json(self, in_basedir: str, out_basedir: str):

        r"""
            Private helper function that patches the interface.json file (if available).
            The patched file will be placed into the output directory.
        Args:
            in_basedir: string-encoded base directory path of the input resources
            out_basedir: string-encoded base directory path of the output resources
        """

        if_json = in_basedir + '/interface.json'
        if not os.path.exists(if_json):
            logger.critical((
                f'\n*********************** WARNING ************************************ \n'
                f'An interface.json file was not found alongside the input model! \n'
                f'E2E resource generation requires this file to work correctly! \n'
                f'Thus the "interface" field of the output *.json files will be left empty. \n'
                f'********************************************************************'
            ))

        else:
            with open(if_json, 'r', encoding='utf8') as f_if:
                if_json_data = json.load(f_if)

            # Sanity check fields
            if not if_json_data.get('input_mapping'):
                logger.error('The found model interface descriptor file %s does not include an "input_mapping" field!', if_json)
                raise RuntimeError

            if not if_json_data.get('outputs'):
                logger.error('The found model interface descriptor file %s does not include an "outputs" field!', if_json)
                raise RuntimeError

            if not if_json_data.get('feedbacks'):
                logger.error('The found model interface descriptor file %s does not include an "feedbacks" field!', if_json)
                raise RuntimeError

            # Get global inputs / outputs of the output graph
            global_inputs_lst, global_outputs_lst = self._original_graph_descriptor[0].get_graph_utils().get_global_io_names(self._original_graph_descriptor[0].get_graph())

            # Cross-check and patch 'input_mapping' and 'outputs' field to reflect possibly changed graph outputs (!patches!)
            inp_diff = list(set(if_json_data['input_mapping'].keys()) - set(global_inputs_lst))
            out_diff = list(set(if_json_data['outputs']) - set(global_outputs_lst))

            # Remove inputs / outputs if any have been removed via graph patches
            if_json_data['input_mapping'] = {key: value for key, value in if_json_data['input_mapping'].items() if key not in inp_diff}
            if_json_data['outputs'] = [out for out in if_json_data['outputs'] if out not in out_diff]

            # Write back manipulated json content, save to disk
            output_if_json = f'{out_basedir}/{os.path.basename(if_json)}'
            with open(output_if_json, 'w', encoding='utf8') as f:
                json.dump(if_json_data, f, indent=2)

    def __create_jsondata_for_split_graph(self, jsonin: OrderedDict) -> OrderedDict:

        r"""
            Private helper function that adds fields relevant for the splitrunner in the output json dict
            Warning: input json file will be deep copied!
        Args:
            jsonin: dict-encoded input json file content
        Returns:
            dict-encoded manipulated json file content
        """

        jsondata = deepcopy(jsonin)

        jsondata['config'] = {}
        jsondata['config']['type'] = "splits"
        jsondata['config']['splits'] = {}

        for sg_desc in self._subnet_graph_descriptor:

            if not isinstance(sg_desc[1], type(self._original_graph_descriptor[0])):
                continue

            jsondata['config']['splits'][sg_desc[0]] = {}
            jsondata['config']['splits'][sg_desc[0]]['config'] = {}
            jsondata['config']['splits'][sg_desc[0]]['config']['model_path'] = os.path.abspath(sg_desc[2])

            graphutils = sg_desc[1].get_graph_utils()

            # Append I/O name and shape information
            in_lst, out_lst = graphutils.get_global_io_names(sg_desc[1].get_graph())
            jsondata['config']['splits'][sg_desc[0]]['inputs'] = OrderedDict()
            for subkey in in_lst:
                jsondata['config']['splits'][sg_desc[0]]['inputs'][subkey] = OrderedDict()
                shp = graphutils.get_node_output_shape(sg_desc[1].get_graph(), subkey)
                shp = shp[0] if len(shp) == 1 else shp
                jsondata['config']['splits'][sg_desc[0]]['inputs'][subkey]['shape'] = shp

            jsondata['config']['splits'][sg_desc[0]]['outputs'] = OrderedDict()
            for subkey in out_lst:
                jsondata['config']['splits'][sg_desc[0]]['outputs'][subkey] = OrderedDict()
                shp = graphutils.get_node_output_shape(sg_desc[1].get_graph(), subkey)
                shp = shp[0] if len(shp) == 1 else shp
                jsondata['config']['splits'][sg_desc[0]]['outputs'][subkey]['shape'] = shp

            # Fetch input / output tensor layout and graph format identifier, convert them to e2e-style output
            tnsr_layout: Any = {TensorLayoutType.NHWC: "channels_last", TensorLayoutType.NCHW: "channels_first"}
            tnsr_layout = tnsr_layout.get(sg_desc[1].get_default_tensor_layout())

            graph_format_id: Any = {"ONNX": "onnx"}
            graph_format_id = graph_format_id.get(sg_desc[1].get_graph_format_id())

            jsondata['config']['splits'][sg_desc[0]]['config']['data_layout_in'] = tnsr_layout
            jsondata['config']['splits'][sg_desc[0]]['config']['data_layout_out'] = tnsr_layout
            jsondata['config']['splits'][sg_desc[0]]['config']['type'] = graph_format_id

        return jsondata

    def __create_qcal_data(self, jsonin: OrderedDict) -> OrderedDict:

        r"""
            Private helper function that adds fields relevant to quantization calibration in the info json dict
            Warning: input json file will be deep copied!
        Args:
            jsonin: dict-encoded input json file content
        Returns:
            dict-encoded manipulated json file content
        """

        jsondata = deepcopy(jsonin)

        jsondata['config'] = {}
        jsondata['config']['type'] = 'qcal'
        jsondata['config']['model_path'] = os.path.abspath(self._original_graph_descriptor[1])
        jsondata['config']['qcal_keep_frames_percent'] = 100.0
        jsondata['config']['qcal_tensors'] = []

        for sg_desc in self._subnet_graph_descriptor:
            graph = sg_desc[1].get_graph()
            graphutils = sg_desc[1].get_graph_utils()
            in_lst, _ = graphutils.get_global_io_names(graph)
            jsondata['config']['qcal_tensors'] += in_lst

        # Filter duplicates
        jsondata['config']['qcal_tensors'] = list(dict.fromkeys(jsondata['config']['qcal_tensors']))

        return jsondata

    @classmethod
    def __fill_in_interface_info(cls, out_basedir: str, jsondata: OrderedDict) -> OrderedDict:

        r"""
            Private helper classmethod function that only fills in the interface-related information in the output JSON dict
        Args:
            cls: class reference
            out_basedir: string-encoded base directory path of the output resources
            jsondata: dict-encoded input json file content
        Returns:
            dict-encoded manipulated json file content
        """

        # Try to fetch the interface.json file which is usually provided for E2E-related graphs in the same directory as the input graph
        interface_json = out_basedir + '/interface.json'
        jsondata['interface'] = {}
        if os.path.exists(interface_json):
            with open(interface_json, 'r', encoding='utf8') as f_if:
                jsondata['interface'] = json.load(f_if)

        return jsondata

    def _generate_surgery_info_file(self, out_basedir: str):

        r"""
            Protected member function defining to generate a surgery info JSON file.
            This implementaton is meant for the E2E tools (e.g., TIDLgen, docker, TDA4SplitRunner etc...)
        Args:
            out_basedir: string-encoded base directory path of the output resources
            jsondata: dict-encoded input json file content
        """

        # Create runner JSON for split graph
        if self._subnet_graph_descriptor:
            splits_jsondata = self.__create_jsondata_for_split_graph(OrderedDict())
            splits_jsondata = self.__fill_in_interface_info(out_basedir, splits_jsondata)
            with open(out_basedir + '/splitrunner.json', 'w', encoding='utf8') as outfile:
                json.dump(splits_jsondata, outfile, indent=4)

    def _generate_qcal_info_file(self, out_basedir: str):

        r"""
            Protected member function defining to generate a quantization calibration splitrunner JSON file.
        Args:
            out_basedir: string-encoded base directory path of the output resources
        """

        # Create qcal JSON for graph
        if self._subnet_graph_descriptor:
            splits_jsondata = self.__create_qcal_data(OrderedDict())
            splits_jsondata = self.__fill_in_interface_info(out_basedir, splits_jsondata)
            with open(out_basedir + '/qcalgen.json', 'w', encoding='utf8') as outfile:
                json.dump(splits_jsondata, outfile, indent=4)

    def _generate_surgery_overview_image(self, out_basedir: str):

        r"""
            Protected member function that creates the corse-grained subgraph overview image
        Args:
            out_basedir: string-encoded base directory path of the output resources
        """

        # No point in generating a surgery overview, if surgery was not requested
        if not self._subnet_graph_descriptor:
            return

        # Create graph, add global input / output nodes
        gviz_graph = Digraph('G', edge_attr={'style': 'dashed', 'fontsize': '16'}, filename=out_basedir + '/cut_overview', format='png')

        gviz_graph.attr('node', shape='box', width='10', height='0.9', style='filled', fillcolor='steelblue', fontsize='25', fontcolor='white')
        gviz_graph.node("Global Inputs")
        gviz_graph.node("Global Outputs")

        # Set basic style for subnet nodes, add them to the visualization graph
        gviz_graph.attr('node', shape='box', width='6', height='1', style='filled', fillcolor='sandybrown', fontcolor='black')

        # Get subnets, filter out duplicates (due to possibly multile backend conversions), keeping the first available alternative
        unique_sn_gds: list = []
        for sn_gd in self._subnet_graph_descriptor:
            if not sn_gd[0] in [subnet[0] for subnet in unique_sn_gds]:
                unique_sn_gds.append(sn_gd)
                gviz_graph.node(sn_gd[0])

        # Get global inputs / outputs
        global_inputs_lst, global_outputs_lst = self._original_graph_descriptor[0].get_graph_utils().get_global_io_names(self._original_graph_descriptor[0].get_graph())

        # Iterate over subnets, get their descriptors & subnet I/O
        for sn_gd in unique_sn_gds:
            sn_graph = sn_gd[1].get_graph()
            sn_graph_utils = sn_gd[1].get_graph_utils()
            sn_inputs_lst, sn_outputs_lst = sn_graph_utils.get_global_io_names(sn_graph)

            for sn_in in sn_inputs_lst:
                if sn_in in global_inputs_lst:
                    gviz_graph.edge("Global Inputs", sn_gd[0], label=sn_in.replace('/', '/\n'))

            for sn_out in sn_outputs_lst:
                if sn_out in global_outputs_lst:
                    gviz_graph.edge(sn_gd[0], "Global Outputs", label=sn_out.replace('/', '/\n'))
                else:
                    for other_sn_gd in unique_sn_gds:
                        other_sn_graph = other_sn_gd[1].get_graph()
                        other_sn_graph_utils = other_sn_gd[1].get_graph_utils()
                        other_sn_inputs_lst, _ = other_sn_graph_utils.get_global_io_names(other_sn_graph)
                        if sn_out in other_sn_inputs_lst:
                            gviz_graph.edge(sn_gd[0], other_sn_gd[0], label=sn_out.replace('/', '/\n'))

        gviz_graph.save()

    def _generate_surgery_overlay_file(self, out_basedir: str):

        r"""
            Member function generate a surgery overlay JSON file which can be loaded to Netron.
        Args:
            out_basedir: string-encoded base directory path of the output resources
        """

        # No point in generating an overlay, if surgery was not requested
        if not self._subnet_graph_descriptor:
            return

        netron_overlay_data = OrderedDict()
        for sg_desc in self._subnet_graph_descriptor:

            if not isinstance(sg_desc[1], type(self._original_graph_descriptor[0])):
                continue

            netron_overlay_data[sg_desc[0]] = sg_desc[1].get_graph_utils().get_all_node_names(sg_desc[1].get_graph())

        # Write final content of output Netron overlay json file
        with open(out_basedir + '/netron_overlay.json', 'w', encoding='utf8') as outfile:
            json.dump(netron_overlay_data, outfile, indent=4)

    def generate_output_resources(self, out_basedir: str):

        r"""
            Member function for E2E-specific implementation of output resource generation
        Args:
            out_basedir: string-encoded base directory path of the output resources
        """

        in_basedir = os.path.abspath(os.path.dirname(self._psr.get_model_path()))

        # 0. copy the input cutspec
        shutil.copyfile(self._psr.get_cutspec(), f'{out_basedir}/{os.path.basename(self._psr.get_cutspec())}')

        # 1. patch and copy the model interface JSON (if exists)
        self._generate_interface_json(in_basedir, out_basedir)

        # 2. generate surgery info json file (also based on the E2E inpterface.json file)
        self._generate_surgery_info_file(out_basedir)

        # 3. generate quantization calibration info json file
        self._generate_qcal_info_file(out_basedir)

        # 4. generating the high-level overview image
        self._generate_surgery_overview_image(out_basedir)

        # 5. generating the netron overlay file
        self._generate_surgery_overlay_file(out_basedir)
