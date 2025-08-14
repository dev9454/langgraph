import numpy as np
import onnx
import subprocess
import numpy as np
from onnx import helper, TensorProto, numpy_helper
from src.onnx.onnx_graph_utils import OnnxGraphUtils

def make_graph():
    input1 = helper.make_tensor_value_info('input1', TensorProto.FLOAT, [1, 3, 224, 224])  
    input2 = helper.make_tensor_value_info('input2', TensorProto.FLOAT, [1, 16, 112, 112])  
    input3 = helper.make_tensor_value_info('input3', TensorProto.FLOAT, [1, 8, 56, 56])    
    output1 = helper.make_tensor_value_info('output1', TensorProto.FLOAT, [1, 3, 224, 224])  
    output2 = helper.make_tensor_value_info('output2', TensorProto.FLOAT, [1, 16, 112, 112])  
    output3 = helper.make_tensor_value_info('output3', TensorProto.FLOAT, [1, 8, 56, 56])  
    value_infos = [] 
    value_infos.append(helper.make_tensor_value_info('conv1_out', TensorProto.FLOAT, [1, 16, 224, 224]))
    value_infos.append(helper.make_tensor_value_info('relu1_out', TensorProto.FLOAT, [1, 16, 224, 224]))
    value_infos.append(helper.make_tensor_value_info('maxpool1_out', TensorProto.FLOAT, [1, 16, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('conv2_out', TensorProto.FLOAT, [1, 16, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('mul_out', TensorProto.FLOAT, [1, 16, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('leakyrelu1_out', TensorProto.FLOAT, [1, 16, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('conv3_out', TensorProto.FLOAT, [1, 32, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('sigmoid1_out', TensorProto.FLOAT, [1, 32, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('maxpool2_out', TensorProto.FLOAT, [1, 32, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('conv4_out', TensorProto.FLOAT, [1, 32, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('tanh1_out', TensorProto.FLOAT, [1, 32, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('split1_out', TensorProto.FLOAT, [1, 16, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('split2_out', TensorProto.FLOAT, [1, 16, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('conv5_out', TensorProto.FLOAT, [1, 8, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('maxpool3_out', TensorProto.FLOAT, [1, 8, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('resize1_out', TensorProto.FLOAT, [1, 16, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('conv6_out', TensorProto.FLOAT, [1, 16, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('conv7_out', TensorProto.FLOAT, [1, 16, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('div_out', TensorProto.FLOAT, [1, 16, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('tanh2_out', TensorProto.FLOAT, [1, 16, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('concat1_out', TensorProto.FLOAT, [1, 72, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('split3_out', TensorProto.FLOAT, [1, 24, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('split4_out', TensorProto.FLOAT, [1, 24, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('split5_out', TensorProto.FLOAT, [1, 24, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('resize2_out', TensorProto.FLOAT, [1, 24, 224, 224]))
    value_infos.append(helper.make_tensor_value_info('resize3_out', TensorProto.FLOAT, [1, 24, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('conv8_out', TensorProto.FLOAT, [1, 24, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('add1_out', TensorProto.FLOAT, [1, 24, 112, 112]))
    value_infos.append(helper.make_tensor_value_info('conv10_out', TensorProto.FLOAT, [1, 8, 56, 56]))
    value_infos.append(helper.make_tensor_value_info('add2_out', TensorProto.FLOAT, [1, 8, 56, 56]))
    weight_data1 = np.random.randn(1, 16, 1, 1).astype(np.float32) * 0.1
    weight_init1 = numpy_helper.from_array(weight_data1, name='shared_weight') 
    weight_data2 = np.random.randn(1, 16, 1, 1).astype(np.float32) * 0.5
    weight_init2 = numpy_helper.from_array(weight_data2, name='shared_weight_renamed')
    conv_weights = []
    conv1_weight_data = np.random.randn(16, 3, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv1_weight_data, name='conv1_weight'))
    conv2_weight_data = np.random.randn(16, 16, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv2_weight_data, name='conv2_weight'))
    conv3_weight_data = np.random.randn(32, 16, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv3_weight_data, name='conv3_weight'))
    conv4_weight_data = np.random.randn(32, 16, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv4_weight_data, name='conv4_weight'))
    conv5_weight_data = np.random.randn(8, 16, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv5_weight_data, name='conv5_weight'))
    conv6_weight_data = np.random.randn(16, 16, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv6_weight_data, name='conv6_weight'))
    conv7_weight_data = np.random.randn(16, 8, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv7_weight_data, name='conv7_weight'))
    conv8_weight_data = np.random.randn(24, 16, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv8_weight_data, name='conv8_weight'))
    conv9_weight_data = np.random.randn(3, 24, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv9_weight_data, name='conv9_weight'))
    conv10_weight_data = np.random.randn(8, 24, 3, 3).astype(np.float32) * 0.1
    conv_weights.append(numpy_helper.from_array(conv10_weight_data, name='conv10_weight'))
    roi = numpy_helper.from_array(np.array([], dtype=np.float32), name='roi')
    scales_down_2x = numpy_helper.from_array(np.array([1.0, 1.0, 0.5, 0.5], dtype=np.float32), name='scales_down_2x')
    scales_up_2x = numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name='scales_up_2x')
    scales_up_4x = numpy_helper.from_array(np.array([1.0, 1.0, 4.0, 4.0], dtype=np.float32), name='scales_up_4x')
    empty_sizes = numpy_helper.from_array(np.array([], dtype=np.int64), name='empty_sizes')
    split1_tensor = numpy_helper.from_array(np.array([16, 16], dtype=np.int64), name='split1_tensor')
    split2_tensor = numpy_helper.from_array(np.array([24, 24, 24], dtype=np.int64), name='split2_tensor')
    nodes = []
    nodes.append(helper.make_node('Conv', ['input1', 'conv1_weight'], ['conv1_out'],name='node1',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Relu', ['conv1_out'], ['relu1_out'], name='node2'))
    nodes.append(helper.make_node('MaxPool', ['relu1_out'], ['maxpool1_out'],name='node3',kernel_shape=[2, 2],strides=[2, 2]))
    nodes.append(helper.make_node('Conv', ['maxpool1_out', 'conv2_weight'], ['conv2_out'],name='node4',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Mul', ['conv2_out', 'shared_weight'], ['mul_out'], name='node5'))
    nodes.append(helper.make_node('LeakyRelu', ['mul_out'], ['leakyrelu1_out'],name='node6',alpha=0.1))
    nodes.append(helper.make_node('Conv', ['maxpool1_out', 'conv3_weight'], ['conv3_out'],name='node7',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Sigmoid', ['conv3_out'], ['sigmoid1_out'], name='node8'))
    nodes.append(helper.make_node('MaxPool', ['sigmoid1_out'], ['maxpool2_out'],name='node9',kernel_shape=[2, 2],strides=[2, 2]))
    nodes.append(helper.make_node('Conv', ['input2', 'conv4_weight'], ['conv4_out'],name='node10',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Tanh', ['conv4_out'], ['tanh1_out'], name='node11'))
    nodes.append(helper.make_node('Split', ['tanh1_out', 'split1_tensor'], ['split1_out', 'split2_out'],name='node12',axis=1))
    nodes.append(helper.make_node('Conv', ['split1_out', 'conv5_weight'], ['conv5_out'],name='node13',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('MaxPool', ['conv5_out'], ['maxpool3_out'],name='node14',kernel_shape=[2, 2],strides=[2, 2]))
    nodes.append(helper.make_node('Resize', ['split2_out', 'roi', 'scales_down_2x', 'empty_sizes'], ['resize1_out'],name='node15',mode='nearest',coordinate_transformation_mode='asymmetric'))
    nodes.append(helper.make_node('Conv', ['resize1_out', 'conv6_weight'], ['conv6_out'],name='node16',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Conv', ['input3', 'conv7_weight'], ['conv7_out'],name='node17',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Div', ['conv7_out', 'shared_weight_renamed'], ['div_out'], name='node18'))
    nodes.append(helper.make_node('Tanh', ['div_out'], ['tanh2_out'], name='node19'))
    nodes.append(helper.make_node('Concat', ['maxpool2_out', 'maxpool3_out', 'conv6_out', 'tanh2_out'], ['concat1_out'],name='node20',axis=1))  
    nodes.append(helper.make_node('Split', ['concat1_out', 'split2_tensor'], ['split3_out', 'split4_out', 'split5_out'],name='node21',axis=1))
    nodes.append(helper.make_node('Resize', ['split3_out', 'roi', 'scales_up_4x', 'empty_sizes'], ['resize2_out'],name='node22',mode='nearest',coordinate_transformation_mode='asymmetric'))
    nodes.append(helper.make_node('Conv', ['resize2_out', 'conv9_weight'], ['output1'],name='node23',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Resize', ['split4_out', 'roi', 'scales_up_2x', 'empty_sizes'], ['resize3_out'],name='node24',mode='nearest',coordinate_transformation_mode='asymmetric'))
    nodes.append(helper.make_node('Conv', ['leakyrelu1_out', 'conv8_weight'], ['conv8_out'],name='node25',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Add', ['resize3_out', 'conv8_out'], ['add1_out'], name='node26'))
    nodes.append(helper.make_node('Sigmoid', ['add1_out'], ['output2'], name='node27'))
    nodes.append(helper.make_node('Conv', ['split5_out', 'conv10_weight'], ['conv10_out'],name='node28',kernel_shape=[3, 3],pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Add', ['conv10_out', 'input3'], ['add2_out'], name='node29'))
    nodes.append(helper.make_node('Tanh', ['add2_out'], ['output3'], name='node30'))
    graph = helper.make_graph(nodes,'complex_branched_model',[input1, input2, input3],
        [output1, output2, output3],[weight_init1, weight_init2] + conv_weights + [roi, scales_down_2x, scales_up_2x, scales_up_4x, empty_sizes,split1_tensor, split2_tensor
        ],value_info=value_infos)
    model = helper.make_model(graph, producer_name='onnx-complex-example')
    model.ir_version = 7
    model.opset_import[0].version = 13
    try:
        onnx.checker.check_model(model)
    except Exception as e:
        raise 

    onnx.save(model, 'main_graph.onnx') 
    return graph
def make_subgraph():
    shapes = [[1, 16, 112, 112], [1, 32, 112, 112], [1, 16, 112, 112]]
    assert len(shapes) == 3
    nodes = [onnx.helper.make_node('LeakyRelu',inputs=['InA1'],outputs=['OutA'],name='LeakyRelu1',alpha=0.1),
            onnx.helper.make_node('LeakyRelu',inputs=['InC1'],outputs=['OutE'],name='LeakyRelu2',alpha=0.1),
            onnx.helper.make_node('Relu',inputs=['InB1'],outputs=['OutB'],name='Relu1'),
            onnx.helper.make_node('Add',inputs=['OutA', 'OutE'],outputs=['OutF'],name='Add1'),
            onnx.helper.make_node('Add',inputs=['OutF', 'OutB'],outputs=['OutC'],name='Add2'),
            onnx.helper.make_node('MaxPool',inputs=['OutC'],outputs=['OutD'],name='MaxPool1',kernel_shape=[2, 2],strides=[2, 2]),
            onnx.helper.make_node('Conv',inputs=['OutD', 'conv1_weight'],outputs=['OutA1'],name='Conv1',kernel_shape=[3, 3],pads=[1, 1, 1, 1]),
            onnx.helper.make_node('Conv',inputs=['OutD', 'weight2'],outputs=['OutB1'],name='Conv2',kernel_shape=[3, 3],pads=[1, 1, 1, 1]),
            onnx.helper.make_node('Conv',inputs=['OutD', 'weight3'],outputs=['OutC1'],name='Conv3',kernel_shape=[3, 3],pads=[1, 1, 1, 1])]
    weight_data1 = np.random.randn(32, 32, 3, 3).astype(np.float32) * 0.1
    weight_init1 = onnx.numpy_helper.from_array(weight_data1, name='conv1_weight')
    weight_data2 = np.random.randn(8, 32, 3, 3).astype(np.float32) * 0.1
    weight_init2 = onnx.numpy_helper.from_array(weight_data2, name='weight2')
    weight_data3 = np.random.randn(16, 32, 3, 3).astype(np.float32) * 0.1
    weight_init3 = onnx.numpy_helper.from_array(weight_data3, name='weight3') 
    initializers = [weight_init1, weight_init2, weight_init3]
    InA1 = onnx.helper.make_tensor_value_info('InA1', onnx.TensorProto.FLOAT, shapes[0])
    InB1 = onnx.helper.make_tensor_value_info('InB1', onnx.TensorProto.FLOAT, shapes[1])
    InC1 = onnx.helper.make_tensor_value_info('InC1', onnx.TensorProto.FLOAT, shapes[2])
    OutA = onnx.helper.make_tensor_value_info('OutA', onnx.TensorProto.FLOAT, shapes[0])  
    OutB = onnx.helper.make_tensor_value_info('OutB', onnx.TensorProto.FLOAT, shapes[1])  
    OutE = onnx.helper.make_tensor_value_info('OutE', onnx.TensorProto.FLOAT, shapes[2])  
    OutF = onnx.helper.make_tensor_value_info('OutF', onnx.TensorProto.FLOAT, shapes[0])  
    OutC = onnx.helper.make_tensor_value_info('OutC', onnx.TensorProto.FLOAT, shapes[1])  
    OutD = onnx.helper.make_tensor_value_info('OutD', onnx.TensorProto.FLOAT, [1, 32, 56, 56])  
    OutA1 = onnx.helper.make_tensor_value_info('OutA1', onnx.TensorProto.FLOAT, [1, 32, 56, 56])
    OutB1 = onnx.helper.make_tensor_value_info('OutB1', onnx.TensorProto.FLOAT, [1, 8, 56, 56])
    OutC1 = onnx.helper.make_tensor_value_info('OutC1', onnx.TensorProto.FLOAT, [1, 16, 56, 56])  
    value_infos = [OutA, OutB, OutC, OutD, OutE, OutF] 
    subgraph = onnx.helper.make_graph(nodes, name="tidl-test-case", inputs=[InA1, InB1, InC1], outputs=[OutB1, OutA1, OutC1],
            initializer=initializers,value_info=value_infos)
    model = onnx.helper.make_model(subgraph, producer_name="tidl-test-suite")
    model.opset_import[0].version = 13 
    try:
        onnx.checker.check_model(model)
    except Exception as e:
        raise 
    onnx.save(model, 'child_graph.onnx')  
    return subgraph  
def test_cut_and_replace_initializer_check():
    graph = make_graph()
    subgraph = make_subgraph()
    subnet_in = ["split2_out","split1_out","conv3_out"]
    subnet_out = ["maxpool2_out","maxpool3_out","conv6_out"]
    final_graph = OnnxGraphUtils.cut_and_replace(graph,subgraph,subnet_in,subnet_out)
    model = helper.make_model(final_graph, producer_name='tested_final1')
    next_node_of_cut_node_after_cut =  OnnxGraphUtils.get_successor_nodeobjs(final_graph,"node7")
    assert next_node_of_cut_node_after_cut[0]  == OnnxGraphUtils.get_nodeobj_by_name(final_graph,"Relu1")
    model.ir_version = 7
    model.opset_import[0].version = 13
    try:
        onnx.checker.check_model(model)
    except Exception as e:
        raise 
    
    onnx.save(model, 'final_graph.onnx')
    print("test_cut_and_replace: Success")

def test_cut_and_replace_nms():
    #test case is for just explaining cut and replace functionality for nms usecase
    completed_sub_proc = subprocess.run(
    "python3 graphsurgery.py --model tests/test_graph_utils/model_files/cut_and_replace/model_nms.onnx --cutspec cutspecs/cut_and_replace_spec.json",
    shell=True)
    assert completed_sub_proc.returncode == 0
    


