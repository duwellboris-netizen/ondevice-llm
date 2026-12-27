import struct, sys
import flatbuffers
import tflite

def u32_vec(b, fn_start, vals):
    fn_start(b, len(vals))
    for v in reversed(vals):
        b.PrependUint32(v)
    return b.EndVector()

def i32_vec(b, fn_start, vals):
    fn_start(b, len(vals))
    for v in reversed(vals):
        b.PrependInt32(v)
    return b.EndVector()

def bytes_vec(b, fn_start, data):
    fn_start(b, len(data))
    b.head = len(b.Bytes) + len(data)  # not needed; use proper prepend
    for x in reversed(data):
        b.PrependUint8(x)
    return b.EndVector()

b = flatbuffers.Builder(1024)

# buffers: 0 empty, 1 weights, 2 bias
bufs = []
for data in (b"", None, None):
    pass

# buffer 0 (empty)
tflite.BufferStart(b)
buf0 = tflite.BufferEnd(b)

# weights [4,8] float32
w = [0.0] * 32
for o in range(4):
    for i in range(8):
        w[o*8+i] = 0.5 if (i % 2 == 0) else -0.25
wbytes = struct.pack("<32f", *w)
tflite.BufferStartDataVector(b, len(wbytes))
for x in reversed(wbytes):
    b.PrependUint8(x)
wdata = b.EndVector()
tflite.BufferStart(b)
tflite.BufferAddData(b, wdata)
buf1 = tflite.BufferEnd(b)

bias = [0.0, 1.0, -1.0, 2.0]
bbytes = struct.pack("<4f", *bias)
tflite.BufferStartDataVector(b, len(bbytes))
for x in reversed(bbytes):
    b.PrependUint8(x)
bdata = b.EndVector()
tflite.BufferStart(b)
tflite.BufferAddData(b, bdata)
buf2 = tflite.BufferEnd(b)

# tensors
def make_tensor(name, shape, type_, buffer_idx):
    n = b.CreateString(name)
    sh = u32_vec(b, tflite.TensorStartShapeVector, shape)
    tflite.TensorStart(b)
    tflite.TensorAddShape(b, sh)
    tflite.TensorAddType(b, type_)
    tflite.TensorAddBuffer(b, buffer_idx)
    tflite.TensorAddName(b, n)
    return tflite.TensorEnd(b)

F32 = int(tflite.TensorType.FLOAT32)
t_in = make_tensor("input", [1, 8], F32, 0)
t_w  = make_tensor("weights", [4, 8], F32, 1)
t_b  = make_tensor("bias", [4], F32, 2)
t_out= make_tensor("output", [1, 4], F32, 0)

# opcode
tflite.OperatorCodeStart(b)
tflite.OperatorCodeAddBuiltinCode(b, int(tflite.BuiltinOperator.FULLY_CONNECTED))
tflite.OperatorCodeAddDeprecatedBuiltinCode(b, int(tflite.BuiltinOperator.FULLY_CONNECTED))
tflite.OperatorCodeAddVersion(b, 1)
opcode = tflite.OperatorCodeEnd(b)

# fully connected options: fused activation RELU (1)
tflite.FullyConnectedOptionsStart(b)
tflite.FullyConnectedOptionsAddFusedActivationFunction(b, int(tflite.ActivationFunctionType.RELU))
fc_opts = tflite.FullyConnectedOptionsEnd(b)

ins = i32_vec(b, tflite.OperatorStartInputsVector, [0, 1, 2])
outs = i32_vec(b, tflite.OperatorStartOutputsVector, [3])
tflite.OperatorStart(b)
tflite.OperatorAddOpcodeIndex(b, 0)
tflite.OperatorAddInputs(b, ins)
tflite.OperatorAddOutputs(b, outs)
tflite.OperatorAddBuiltinOptionsType(b, int(tflite.BuiltinOptions.FullyConnectedOptions))
tflite.OperatorAddBuiltinOptions(b, fc_opts)
op0 = tflite.OperatorEnd(b)

tensors = tflite.SubGraphStartTensorsVector(b, 4)
for t in reversed([t_in, t_w, t_b, t_out]):
    b.PrependUOffsetTRelative(t)
tensors_v = b.EndVector()

sub_ins = u32_vec(b, tflite.SubGraphStartInputsVector, [0])
sub_outs = u32_vec(b, tflite.SubGraphStartOutputsVector, [3])
tflite.SubGraphStartOperatorsVector(b, 1); b.PrependUOffsetTRelative(op0); sub_ops = b.EndVector()
sub_name = b.CreateString("main")
tflite.SubGraphStart(b)
tflite.SubGraphAddTensors(b, tensors_v)
tflite.SubGraphAddInputs(b, sub_ins)
tflite.SubGraphAddOutputs(b, sub_outs)
tflite.SubGraphAddOperators(b, sub_ops)
tflite.SubGraphAddName(b, sub_name)
sub0 = tflite.SubGraphEnd(b)

buffers_v = tflite.ModelStartBuffersVector(b, 3)
for x in reversed([buf0, buf1, buf2]):
    b.PrependUOffsetTRelative(x)
buffers_v = b.EndVector()

tflite.ModelStartOperatorCodesVector(b, 1); b.PrependUOffsetTRelative(opcode); opcodes_v = b.EndVector()
tflite.ModelStartSubgraphsVector(b, 1); b.PrependUOffsetTRelative(sub0); subs_v = b.EndVector()
desc = b.CreateString("tiny_fc_relu")

tflite.ModelStart(b)
tflite.ModelAddVersion(b, 3)
tflite.ModelAddOperatorCodes(b, opcodes_v)
tflite.ModelAddSubgraphs(b, subs_v)
tflite.ModelAddDescription(b, desc)
tflite.ModelAddBuffers(b, buffers_v)
model = tflite.ModelEnd(b)
b.Finish(model, b"TFL3")

out = sys.argv[1] if len(sys.argv) > 1 else "tiny_fc_relu.tflite"
open(out, "wb").write(bytes(b.Output()))
print("wrote", out, len(b.Output()), "bytes")
