import struct, sys
import flatbuffers, tflite

b = flatbuffers.Builder(2048)
def vec_u32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependUint32(v)
    return b.EndVector()
def vec_i32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependInt32(v)
    return b.EndVector()

# buffer 0 empty
tflite.BufferStart(b); buf0 = tflite.BufferEnd(b)
# filter [1,3,3,1] float32
f = [0.0]*9; f[4] = 1.0  # identity center
fb = struct.pack("<9f", *f)
tflite.BufferStartDataVector(b, len(fb))
for x in reversed(fb): b.PrependUint8(x)
fd = b.EndVector(); tflite.BufferStart(b); tflite.BufferAddData(b, fd); buf1 = tflite.BufferEnd(b)
# bias [1]
bb = struct.pack("<1f", 0.0)
tflite.BufferStartDataVector(b, len(bb))
for x in reversed(bb): b.PrependUint8(x)
bd = b.EndVector(); tflite.BufferStart(b); tflite.BufferAddData(b, bd); buf2 = tflite.BufferEnd(b)

def tensor(name, shape, type_, buf):
    n = b.CreateString(name); sh = vec_u32(tflite.TensorStartShapeVector, shape)
    tflite.TensorStart(b); tflite.TensorAddShape(b, sh); tflite.TensorAddType(b, type_)
    tflite.TensorAddBuffer(b, buf); tflite.TensorAddName(b, n); return tflite.TensorEnd(b)

F32 = int(tflite.TensorType.FLOAT32)
t_in = tensor("input", [1, 8, 8, 1], F32, 0)
t_f  = tensor("filter", [1, 3, 3, 1], F32, 1)
t_b  = tensor("bias", [1], F32, 2)
t_out= tensor("output", [1, 6, 6, 1], F32, 0)

tflite.OperatorCodeStart(b)
tflite.OperatorCodeAddBuiltinCode(b, int(tflite.BuiltinOperator.CONV_2D))
tflite.OperatorCodeAddDeprecatedBuiltinCode(b, int(tflite.BuiltinOperator.CONV_2D))
tflite.OperatorCodeAddVersion(b, 1)
opcode = tflite.OperatorCodeEnd(b)

# Conv2DOptions: padding=VALID(0), stride_w=1, stride_h=1, fused_activation=RELU(1), dilation_w=1, dilation_h=1
tflite.Conv2DOptionsStart(b)
tflite.Conv2DOptionsAddPadding(b, int(tflite.Padding.VALID))
tflite.Conv2DOptionsAddStrideW(b, 1)
tflite.Conv2DOptionsAddStrideH(b, 1)
tflite.Conv2DOptionsAddFusedActivationFunction(b, int(tflite.ActivationFunctionType.RELU))
tflite.Conv2DOptionsAddDilationWFactor(b, 1)
tflite.Conv2DOptionsAddDilationHFactor(b, 1)
copts = tflite.Conv2DOptionsEnd(b)

ins = vec_i32(tflite.OperatorStartInputsVector, [0,1,2]); outs = vec_i32(tflite.OperatorStartOutputsVector, [3])
tflite.OperatorStart(b); tflite.OperatorAddOpcodeIndex(b, 0); tflite.OperatorAddInputs(b, ins)
tflite.OperatorAddOutputs(b, outs)
tflite.OperatorAddBuiltinOptionsType(b, int(tflite.BuiltinOptions.Conv2DOptions))
tflite.OperatorAddBuiltinOptions(b, copts); op0 = tflite.OperatorEnd(b)

tflite.SubGraphStartTensorsVector(b, 4)
for t in reversed([t_in, t_f, t_b, t_out]): b.PrependUOffsetTRelative(t)
tv = b.EndVector()
sins = vec_u32(tflite.SubGraphStartInputsVector, [0]); souts = vec_u32(tflite.SubGraphStartOutputsVector, [3])
tflite.SubGraphStartOperatorsVector(b, 1); b.PrependUOffsetTRelative(op0); sops = b.EndVector()
sname = b.CreateString("main")
tflite.SubGraphStart(b); tflite.SubGraphAddTensors(b, tv); tflite.SubGraphAddInputs(b, sins)
tflite.SubGraphAddOutputs(b, souts); tflite.SubGraphAddOperators(b, sops); tflite.SubGraphAddName(b, sname)
sub0 = tflite.SubGraphEnd(b)

tflite.ModelStartBuffersVector(b, 3)
for x in reversed([buf0, buf1, buf2]): b.PrependUOffsetTRelative(x)
bufs = b.EndVector()
tflite.ModelStartOperatorCodesVector(b, 1); b.PrependUOffsetTRelative(opcode); ocs = b.EndVector()
tflite.ModelStartSubgraphsVector(b, 1); b.PrependUOffsetTRelative(sub0); sgs = b.EndVector()
desc = b.CreateString("tiny_conv_relu")
tflite.ModelStart(b); tflite.ModelAddVersion(b, 3); tflite.ModelAddOperatorCodes(b, ocs)
tflite.ModelAddSubgraphs(b, sgs); tflite.ModelAddDescription(b, desc); tflite.ModelAddBuffers(b, bufs)
model = tflite.ModelEnd(b); b.Finish(model, b"TFL3")
out = sys.argv[1] if len(sys.argv) > 1 else "tiny_conv_relu.tflite"
open(out, "wb").write(bytes(b.Output())); print("wrote", out, len(b.Output()))
