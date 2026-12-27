import struct, sys, numpy as np
import flatbuffers, tflite

import sys as _s
IN = int(_s.argv[2]) if len(_s.argv)>2 else 2048
OUT = int(_s.argv[3]) if len(_s.argv)>3 else 32768
B = int(_s.argv[4]) if len(_s.argv)>4 else 1
rng = np.random.default_rng(1)
w = rng.integers(0, 256, size=(OUT, IN), dtype=np.uint8).tobytes()
bias = np.zeros(OUT, dtype=np.int32).tobytes()

b = flatbuffers.Builder(OUT*IN + 1024*1024)
def vec_u32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependUint32(v)
    return b.EndVector()
def vec_i32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependInt32(v)
    return b.EndVector()

tflite.BufferStart(b); buf0 = tflite.BufferEnd(b)

wv = b.CreateByteVector(w)
tflite.BufferStart(b); tflite.BufferAddData(b, wv); buf1 = tflite.BufferEnd(b)
bv = b.CreateByteVector(bias)
tflite.BufferStart(b); tflite.BufferAddData(b, bv); buf2 = tflite.BufferEnd(b)

def tensor(name, shape, type_, buf, q=None):
    n = b.CreateString(name); sh = vec_u32(tflite.TensorStartShapeVector, shape)
    if q is not None:
        scale, zp = q
        tflite.QuantizationParametersStartScaleVector(b, 1)
        b.PrependFloat32(scale)
        sv = b.EndVector()
        zv = vec_i32(tflite.QuantizationParametersStartZeroPointVector, [zp])
        tflite.QuantizationParametersStart(b)
        tflite.QuantizationParametersAddScale(b, sv)
        tflite.QuantizationParametersAddZeroPoint(b, zv)
        qp = tflite.QuantizationParametersEnd(b)
    else:
        qp = None
    tflite.TensorStart(b); tflite.TensorAddShape(b, sh); tflite.TensorAddType(b, type_)
    tflite.TensorAddBuffer(b, buf); tflite.TensorAddName(b, n)
    if qp is not None: tflite.TensorAddQuantization(b, qp)
    return tflite.TensorEnd(b)

U8 = int(tflite.TensorType.UINT8); I8 = int(tflite.TensorType.INT8); I32 = int(tflite.TensorType.INT32)
t_in = tensor("input", [B, IN], I8, 0, (0.02, 0))
t_w  = tensor("weights", [OUT, IN], I8, 1, (0.02, 0))
t_b  = tensor("bias", [OUT], I32, 2, (0.0004, 0))
t_out= tensor("output", [B, OUT], I8, 0, (0.04, 0))

tflite.OperatorCodeStart(b)
tflite.OperatorCodeAddBuiltinCode(b, int(tflite.BuiltinOperator.FULLY_CONNECTED))
tflite.OperatorCodeAddDeprecatedBuiltinCode(b, int(tflite.BuiltinOperator.FULLY_CONNECTED))
tflite.OperatorCodeAddVersion(b, 4)
opcode = tflite.OperatorCodeEnd(b)

tflite.FullyConnectedOptionsStart(b)
tflite.FullyConnectedOptionsAddFusedActivationFunction(b, 0)
copts = tflite.FullyConnectedOptionsEnd(b)

ins = vec_i32(tflite.OperatorStartInputsVector, [0,1,2]); outs = vec_i32(tflite.OperatorStartOutputsVector, [3])
tflite.OperatorStart(b); tflite.OperatorAddOpcodeIndex(b, 0); tflite.OperatorAddInputs(b, ins)
tflite.OperatorAddOutputs(b, outs)
tflite.OperatorAddBuiltinOptionsType(b, int(tflite.BuiltinOptions.FullyConnectedOptions))
tflite.OperatorAddBuiltinOptions(b, copts); op0 = tflite.OperatorEnd(b)

tflite.SubGraphStartTensorsVector(b, 4)
for t in reversed([t_in, t_w, t_b, t_out]): b.PrependUOffsetTRelative(t)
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
desc = b.CreateString("big_fc_int8")
tflite.ModelStart(b); tflite.ModelAddVersion(b, 3); tflite.ModelAddOperatorCodes(b, ocs)
tflite.ModelAddSubgraphs(b, sgs); tflite.ModelAddDescription(b, desc); tflite.ModelAddBuffers(b, bufs)
model = tflite.ModelEnd(b); b.Finish(model, b"TFL3")
out = sys.argv[1] if len(sys.argv) > 1 else "big_fc_int8.tflite"
open(out, "wb").write(bytes(b.Output())); print("wrote", out, len(b.Output()))
