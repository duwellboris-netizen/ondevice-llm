import struct, sys, numpy as np
import flatbuffers, tflite

IN, H, OUT = 2048, 2048, 8192
rng = np.random.default_rng(1)
w1 = rng.integers(-128, 127, size=(H, IN), dtype=np.int8).tobytes()
b1 = np.zeros(H, dtype=np.int32).tobytes()
w2 = rng.integers(-128, 127, size=(OUT, H), dtype=np.int8).tobytes()
b2 = np.zeros(OUT, dtype=np.int32).tobytes()

b = flatbuffers.Builder(IN*H + H*OUT + 1024*1024)
def vec_u32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependUint32(v)
    return b.EndVector()
def vec_i32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependInt32(v)
    return b.EndVector()

tflite.BufferStart(b); buf0 = tflite.BufferEnd(b)
def mkdata(data):
    v = b.CreateByteVector(data)
    tflite.BufferStart(b); tflite.BufferAddData(b, v); return tflite.BufferEnd(b)
buf_w1, buf_b1, buf_w2, buf_b2 = mkdata(w1), mkdata(b1), mkdata(w2), mkdata(b2)

I8 = int(tflite.TensorType.INT8); I32 = int(tflite.TensorType.INT32)
def tensor(name, shape, type_, buf, q=None):
    n = b.CreateString(name); sh = vec_u32(tflite.TensorStartShapeVector, shape)
    qp = None
    if q is not None:
        scale, zp = q
        tflite.QuantizationParametersStartScaleVector(b, 1); b.PrependFloat32(scale); sv = b.EndVector()
        zv = vec_i32(tflite.QuantizationParametersStartZeroPointVector, [zp])
        tflite.QuantizationParametersStart(b); tflite.QuantizationParametersAddScale(b, sv)
        tflite.QuantizationParametersAddZeroPoint(b, zv); qp = tflite.QuantizationParametersEnd(b)
    tflite.TensorStart(b); tflite.TensorAddShape(b, sh); tflite.TensorAddType(b, type_)
    tflite.TensorAddBuffer(b, buf); tflite.TensorAddName(b, n)
    if qp is not None: tflite.TensorAddQuantization(b, qp)
    return tflite.TensorEnd(b)

t_in  = tensor("input", [1, IN], I8, 0, (0.02, 0))
t_w1  = tensor("w1", [H, IN], I8, 1, (0.02, 0))
t_b1  = tensor("b1", [H], I32, 2, (0.0004, 0))
t_h1  = tensor("h1", [1, H], I8, 0, (0.02, 0))
t_h1r = tensor("h1r", [1, H], I8, 0, (0.02, 0))
t_w2  = tensor("w2", [OUT, H], I8, 3, (0.02, 0))
t_b2  = tensor("b2", [OUT], I32, 4, (0.0004, 0))
t_out = tensor("output", [1, OUT], I8, 0, (0.04, 0))

# opcodes: 0=FC, 1=RELU
tflite.OperatorCodeStart(b); tflite.OperatorCodeAddBuiltinCode(b, 9); tflite.OperatorCodeAddDeprecatedBuiltinCode(b, 9); tflite.OperatorCodeAddVersion(b, 4); oc_fc = tflite.OperatorCodeEnd(b)
tflite.OperatorCodeStart(b); tflite.OperatorCodeAddBuiltinCode(b, 19); tflite.OperatorCodeAddDeprecatedBuiltinCode(b, 19); tflite.OperatorCodeAddVersion(b, 2); oc_relu = tflite.OperatorCodeEnd(b)

tflite.FullyConnectedOptionsStart(b); tflite.FullyConnectedOptionsAddFusedActivationFunction(b, 0); fc_opts = tflite.FullyConnectedOptionsEnd(b)


def mkop(opcode, ins, outs, opt_type, opt):
    iv = vec_i32(tflite.OperatorStartInputsVector, ins); ov = vec_i32(tflite.OperatorStartOutputsVector, outs)
    tflite.OperatorStart(b); tflite.OperatorAddOpcodeIndex(b, opcode); tflite.OperatorAddInputs(b, iv); tflite.OperatorAddOutputs(b, ov)
    if opt is not None:
        tflite.OperatorAddBuiltinOptionsType(b, opt_type); tflite.OperatorAddBuiltinOptions(b, opt)
    return tflite.OperatorEnd(b)

op0 = mkop(0, [0,1,2], [3], int(tflite.BuiltinOptions.FullyConnectedOptions), fc_opts)
op1 = mkop(1, [3], [4], 0, None)
op2 = mkop(0, [4,5,6], [7], int(tflite.BuiltinOptions.FullyConnectedOptions), fc_opts)

tflite.SubGraphStartTensorsVector(b, 8)
for t in reversed([t_in, t_w1, t_b1, t_h1, t_h1r, t_w2, t_b2, t_out]): b.PrependUOffsetTRelative(t)
tv = b.EndVector()
sins = vec_u32(tflite.SubGraphStartInputsVector, [0]); souts = vec_u32(tflite.SubGraphStartOutputsVector, [7])
tflite.SubGraphStartOperatorsVector(b, 3)
for o in reversed([op0, op1, op2]): b.PrependUOffsetTRelative(o)
sops = b.EndVector()
sname = b.CreateString("main")
tflite.SubGraphStart(b); tflite.SubGraphAddTensors(b, tv); tflite.SubGraphAddInputs(b, sins)
tflite.SubGraphAddOutputs(b, souts); tflite.SubGraphAddOperators(b, sops); tflite.SubGraphAddName(b, sname); sub0 = tflite.SubGraphEnd(b)

tflite.ModelStartBuffersVector(b, 5)
for x in reversed([buf0, buf_w1, buf_b1, buf_w2, buf_b2]): b.PrependUOffsetTRelative(x)
bufs = b.EndVector()
tflite.ModelStartOperatorCodesVector(b, 2)
for x in reversed([oc_fc, oc_relu]): b.PrependUOffsetTRelative(x)
ocs = b.EndVector()
tflite.ModelStartSubgraphsVector(b, 1); b.PrependUOffsetTRelative(sub0); sgs = b.EndVector()
desc = b.CreateString("fc_relu_fc")
tflite.ModelStart(b); tflite.ModelAddVersion(b, 3); tflite.ModelAddOperatorCodes(b, ocs)
tflite.ModelAddSubgraphs(b, sgs); tflite.ModelAddDescription(b, desc); tflite.ModelAddBuffers(b, bufs)
model = tflite.ModelEnd(b); b.Finish(model, b"TFL3")
out = sys.argv[1] if len(sys.argv) > 1 else "chain2_int8.tflite"
open(out, "wb").write(bytes(b.Output())); print("wrote", out, len(b.Output()))
