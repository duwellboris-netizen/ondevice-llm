import numpy as np
import flatbuffers, tflite
IN = 2048
rng = np.random.default_rng(1)
w = rng.integers(-128, 127, size=(IN, IN), dtype=np.int8).tobytes()
bias = np.zeros(IN, dtype=np.int32).tobytes()
b = flatbuffers.Builder(IN*IN + 4096)
def vec_u32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependUint32(v)
    return b.EndVector()
def vec_i32(fn, vals):
    fn(b, len(vals))
    for v in reversed(vals): b.PrependInt32(v)
    return b.EndVector()
tflite.BufferStart(b); buf0 = tflite.BufferEnd(b)
def mkdata(d):
    v = b.CreateByteVector(d); tflite.BufferStart(b); tflite.BufferAddData(b, v); return tflite.BufferEnd(b)
bw, bb = mkdata(w), mkdata(bias)
axis_data = b.CreateByteVector(np.array([1], dtype=np.int32).tobytes())
tflite.BufferStart(b); tflite.BufferAddData(b, axis_data); bax = tflite.BufferEnd(b)

I8 = int(tflite.TensorType.INT8); I32 = int(tflite.TensorType.INT32)
def tensor(name, shape, type_, buf, q=None):
    n = b.CreateString(name); sh = vec_u32(tflite.TensorStartShapeVector, shape); qp = None
    if q is not None:
        sc, zp = q
        tflite.QuantizationParametersStartScaleVector(b, 1); b.PrependFloat32(sc); sv = b.EndVector()
        zv = vec_i32(tflite.QuantizationParametersStartZeroPointVector, [zp])
        tflite.QuantizationParametersStart(b); tflite.QuantizationParametersAddScale(b, sv)
        tflite.QuantizationParametersAddZeroPoint(b, zv); qp = tflite.QuantizationParametersEnd(b)
    tflite.TensorStart(b); tflite.TensorAddShape(b, sh); tflite.TensorAddType(b, type_)
    tflite.TensorAddBuffer(b, buf); tflite.TensorAddName(b, n)
    if qp is not None: tflite.TensorAddQuantization(b, qp)
    return tflite.TensorEnd(b)

t_in  = tensor("input", [1, IN], I8, 0, (0.02, 0))
t_w   = tensor("w", [IN, IN], I8, 1, (0.02, 0))
t_b   = tensor("b", [IN], I32, 2, (0.0004, 0))
t_h   = tensor("h", [1, IN], I8, 0, (0.02, 0))
t_ax  = tensor("axis", [1], I32, 3)
t_out = tensor("output", [1], I8, 0, (0.02, 0))

def opcode(code, ver):
    tflite.OperatorCodeStart(b); tflite.OperatorCodeAddBuiltinCode(b, code); tflite.OperatorCodeAddDeprecatedBuiltinCode(b, code); tflite.OperatorCodeAddVersion(b, ver); return tflite.OperatorCodeEnd(b)
oc_fc = opcode(9, 4); oc_mean = opcode(int(tflite.BuiltinOperator.MEAN), 2)

tflite.FullyConnectedOptionsStart(b); tflite.FullyConnectedOptionsAddFusedActivationFunction(b, 0); fc_opts = tflite.FullyConnectedOptionsEnd(b)
tflite.ReducerOptionsStart(b); tflite.ReducerOptionsAddKeepDims(b, 0); mean_opts = tflite.ReducerOptionsEnd(b)

def mkop(opc, ins, outs, ot, o):
    iv = vec_i32(tflite.OperatorStartInputsVector, ins); ov = vec_i32(tflite.OperatorStartOutputsVector, outs)
    tflite.OperatorStart(b); tflite.OperatorAddOpcodeIndex(b, opc); tflite.OperatorAddInputs(b, iv); tflite.OperatorAddOutputs(b, ov)
    tflite.OperatorAddBuiltinOptionsType(b, ot); tflite.OperatorAddBuiltinOptions(b, o); return tflite.OperatorEnd(b)
op0 = mkop(0, [0,1,2], [3], int(tflite.BuiltinOptions.FullyConnectedOptions), fc_opts)
op1 = mkop(1, [3,4], [5], int(tflite.BuiltinOptions.ReducerOptions), mean_opts)

tflite.SubGraphStartTensorsVector(b, 6)
for t in reversed([t_in,t_w,t_b,t_h,t_ax,t_out]): b.PrependUOffsetTRelative(t)
tv = b.EndVector()
sins = vec_u32(tflite.SubGraphStartInputsVector, [0]); souts = vec_u32(tflite.SubGraphStartOutputsVector, [5])
tflite.SubGraphStartOperatorsVector(b, 2); b.PrependUOffsetTRelative(op1); b.PrependUOffsetTRelative(op0); sops = b.EndVector()
sn = b.CreateString("main")
tflite.SubGraphStart(b); tflite.SubGraphAddTensors(b, tv); tflite.SubGraphAddInputs(b, sins)
tflite.SubGraphAddOutputs(b, souts); tflite.SubGraphAddOperators(b, sops); tflite.SubGraphAddName(b, sn); sub0 = tflite.SubGraphEnd(b)

tflite.ModelStartBuffersVector(b, 4)
for x in reversed([buf0,bw,bb,bax]): b.PrependUOffsetTRelative(x)
bufs = b.EndVector()
tflite.ModelStartOperatorCodesVector(b, 2)
for x in reversed([oc_fc, oc_mean]): b.PrependUOffsetTRelative(x)
ocs = b.EndVector()
tflite.ModelStartSubgraphsVector(b, 1); b.PrependUOffsetTRelative(sub0); sgs = b.EndVector()
desc = b.CreateString("fc_mean_partial")
tflite.ModelStart(b); tflite.ModelAddVersion(b, 3); tflite.ModelAddOperatorCodes(b, ocs)
tflite.ModelAddSubgraphs(b, sgs); tflite.ModelAddDescription(b, desc); tflite.ModelAddBuffers(b, bufs)
model = tflite.ModelEnd(b); b.Finish(model, b"TFL3")
open("partial_fc_mean.tflite","wb").write(bytes(b.Output())); print("wrote partial_fc_mean.tflite")
