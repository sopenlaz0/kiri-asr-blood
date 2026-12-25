#!/usr/bin/env python3
"""Compile a static-shape simplified Kiri Zipformer ONNX encoder into a flat
binary `.mpsg` graph IR for zero-dependency Apple Metal MPSGraph execution."""

import argparse
import os
import struct
import numpy as np
import onnx
from onnx import numpy_helper

MAGIC = b"MPSG"
VERSION = 1

DTYPE_F16 = 0
DTYPE_F32 = 1
DTYPE_I64 = 2
DTYPE_I32 = 3
DTYPE_BOOL = 4

ONNX_TO_DTYPE = {
    10: DTYPE_F16,
    1: DTYPE_F32,
    7: DTYPE_I64,
    6: DTYPE_I32,
    9: DTYPE_BOOL,
}

OP_CODES = {
    "Add": 1,
    "Sub": 2,
    "Mul": 3,
    "Gemm": 4,
    "MatMul": 5,
    "Conv": 6,
    "Reshape": 7,
    "Transpose": 8,
    "Slice": 9,
    "Concat": 10,
    "Unsqueeze": 11,
    "Expand": 12,
    "Tile": 13,
    "Exp": 14,
    "Log": 15,
    "Pow": 16,
    "Sigmoid": 17,
    "Tanh": 18,
    "Softmax": 19,
    "ReduceMean": 20,
    "ReduceSum": 21,
    "Max": 22,
    "Abs": 23,
    "Neg": 24,
    "Equal": 25,
    "LessOrEqual": 26,
    "Where": 27,
    "Cast": 28,
    "GatherElements": 29,
}


def get_attr_int(node, name, default=0):
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return default


def get_attr_ints(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return [int(x) for x in a.ints]
    return list(default) if default is not None else []


def export_mpsg(onnx_path: str, out_path: str, use_fp16: bool = True):
    m = onnx.load(onnx_path)
    g = m.graph

    # Collect all constant arrays (initializers + Constant nodes)
    const_arrays = {}
    for init in g.initializer:
        const_arrays[init.name] = numpy_helper.to_array(init)
    for node in g.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    const_arrays[node.output[0]] = numpy_helper.to_array(a.t)

    # Determine batch size from 'x' input [N, T, 80]
    batch_size = int(g.input[0].type.tensor_type.shape.dim[0].dim_value)
    assert batch_size > 0, "ONNX graph must have static batch size"

    # Identify which constant names are ONLY used as compile-time shape/slice/axis
    # attributes vs actually needed as runtime tensor initializers.
    aux_const_only_ops = {
        "Reshape": {1},
        "Slice": {1, 2, 3, 4},
        "Expand": {1},
        "Tile": {1},
        "Unsqueeze": {1},
        "ReduceSum": {1},
    }
    used_as_tensor = set()
    for node in g.node:
        if node.op_type == "Constant":
            continue
        skip_idxs = aux_const_only_ops.get(node.op_type, set())
        for idx, inp_name in enumerate(node.input):
            if inp_name and idx not in skip_idxs:
                used_as_tensor.add(inp_name)
    for out in g.output:
        used_as_tensor.add(out.name)

    name_to_id = {}

    def get_id(name: str) -> int:
        if name not in name_to_id:
            name_to_id[name] = len(name_to_id)
        return name_to_id[name]

    # 1. Inputs (preserve exact order: x first, then 74 states)
    inputs_spec = []
    for inp in g.input:
        tid = get_id(inp.name)
        tt = inp.type.tensor_type
        dims = [int(d.dim_value) for d in tt.shape.dim]
        onnx_dt = tt.elem_type
        dt = DTYPE_F16 if (use_fp16 and onnx_dt == 1) else ONNX_TO_DTYPE[onnx_dt]
        # Detect batch axis for state reset
        if inp.name == "x":
            baxis = 0
        elif "cached_key" in inp.name or "cached_val" in inp.name:
            baxis = 1
        else:
            baxis = 0
        inputs_spec.append((tid, dt, baxis, dims))

    # 2. Runtime initializers (only constants actually consumed as tensors)
    inits_spec = []
    for cname, arr in const_arrays.items():
        if cname not in used_as_tensor:
            continue
        tid = get_id(cname)
        a = np.ascontiguousarray(arr)
        if a.dtype == np.float32:
            if use_fp16:
                # Clamp extreme float32 constants (e.g. -1e9 mask values) to fp16 range
                a = np.clip(a, -65000.0, 65000.0).astype(np.float16)
                dt = DTYPE_F16
            else:
                dt = DTYPE_F32
        elif a.dtype == np.float16:
            dt = DTYPE_F16
        elif a.dtype == np.int64:
            dt = DTYPE_I64
        elif a.dtype == np.int32:
            dt = DTYPE_I32
        elif a.dtype == np.bool_:
            dt = DTYPE_BOOL
        else:
            raise ValueError(f"Unsupported initializer dtype {a.dtype} for {cname}")
        dims = [int(d) for d in a.shape]
        inits_spec.append((tid, dt, dims, a.tobytes()))

    # 3. Ops in topological order
    ops_spec = []
    for node in g.node:
        op = node.op_type
        if op == "Constant":
            continue
        if op not in OP_CODES:
            raise ValueError(f"Unsupported ONNX op: {op}")
        opcode = OP_CODES[op]
        out_id = get_id(node.output[0])
        in_ids = []
        i64_attrs = []

        if op == "Reshape":
            in_ids = [get_id(node.input[0])]
            shape = [int(x) for x in const_arrays[node.input[1]].reshape(-1)]
            i64_attrs = shape
        elif op == "Transpose":
            in_ids = [get_id(node.input[0])]
            i64_attrs = get_attr_ints(node, "perm")
        elif op == "Slice":
            in_ids = [get_id(node.input[0])]
            starts = [int(x) for x in const_arrays[node.input[1]].reshape(-1)]
            ends = [int(x) for x in const_arrays[node.input[2]].reshape(-1)]
            if len(node.input) > 3 and node.input[3]:
                axes = [int(x) for x in const_arrays[node.input[3]].reshape(-1)]
            else:
                axes = list(range(len(starts)))
            if len(node.input) > 4 and node.input[4]:
                steps = [int(x) for x in const_arrays[node.input[4]].reshape(-1)]
            else:
                steps = [1] * len(starts)
            # Clamp huge INT64_MAX ends to 2^30 for MPSGraph
            ends = [min(e, 1073741824) if e > 0 else e for e in ends]
            i64_attrs = [len(starts)] + starts + ends + axes + steps
        elif op == "Concat":
            in_ids = [get_id(x) for x in node.input]
            i64_attrs = [get_attr_int(node, "axis", 0)]
        elif op == "Unsqueeze":
            in_ids = [get_id(node.input[0])]
            axes = [int(x) for x in const_arrays[node.input[1]].reshape(-1)]
            i64_attrs = axes
        elif op == "Expand":
            in_ids = [get_id(node.input[0])]
            shape = [int(x) for x in const_arrays[node.input[1]].reshape(-1)]
            i64_attrs = shape
        elif op == "Tile":
            in_ids = [get_id(node.input[0])]
            reps = [int(x) for x in const_arrays[node.input[1]].reshape(-1)]
            i64_attrs = reps
        elif op == "Conv":
            in_ids = [get_id(x) for x in node.input if x]
            group = get_attr_int(node, "group", 1)
            strides = get_attr_ints(node, "strides", [1])
            pads = get_attr_ints(node, "pads", [0, 0])
            is_1d = 1 if len(strides) == 1 else 0
            if is_1d:
                sh, sw = 1, strides[0]
                pt, pb, pl, pr = 0, 0, pads[0], pads[1]
            else:
                sh, sw = strides[0], strides[1]
                pt, pl, pb, pr = pads[0], pads[1], pads[2], pads[3]
            i64_attrs = [group, sh, sw, pt, pb, pl, pr, is_1d]
        elif op == "Softmax":
            in_ids = [get_id(node.input[0])]
            i64_attrs = [get_attr_int(node, "axis", -1)]
        elif op == "GatherElements":
            in_ids = [get_id(node.input[0]), get_id(node.input[1])]
            i64_attrs = [get_attr_int(node, "axis", 0)]
        elif op == "ReduceMean":
            in_ids = [get_id(node.input[0])]
            kd = get_attr_int(node, "keepdims", 1)
            axes = get_attr_ints(node, "axes", [-1])
            i64_attrs = [kd] + axes
        elif op == "ReduceSum":
            in_ids = [get_id(node.input[0])]
            kd = get_attr_int(node, "keepdims", 1)
            axes = [int(x) for x in const_arrays[node.input[1]].reshape(-1)]
            i64_attrs = [kd] + axes
        elif op == "Cast":
            in_ids = [get_id(node.input[0])]
            to_onnx = get_attr_int(node, "to", 1)
            to_dt = DTYPE_F16 if (use_fp16 and to_onnx == 1) else ONNX_TO_DTYPE[to_onnx]
            i64_attrs = [to_dt]
        else:
            in_ids = [get_id(x) for x in node.input if x]

        ops_spec.append((opcode, in_ids, out_id, i64_attrs))

    # 4. Outputs (preserve exact order)
    outputs_spec = []
    for out in g.output:
        tid = get_id(out.name)
        tt = out.type.tensor_type
        dims = [int(d.dim_value) for d in tt.shape.dim]
        onnx_dt = tt.elem_type
        dt = DTYPE_F16 if (use_fp16 and onnx_dt == 1) else ONNX_TO_DTYPE[onnx_dt]
        outputs_spec.append((tid, dt, dims))

    # Write flat binary
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(
            "<7I",
            VERSION,
            batch_size,
            len(name_to_id),
            len(inputs_spec),
            len(outputs_spec),
            len(inits_spec),
            len(ops_spec),
        ))
        for tid, dt, baxis, dims in inputs_spec:
            f.write(struct.pack("<IIiI", tid, dt, baxis, len(dims)))
            if dims:
                f.write(struct.pack(f"<{len(dims)}q", *dims))
        for tid, dt, dims in outputs_spec:
            f.write(struct.pack("<III", tid, dt, len(dims)))
            if dims:
                f.write(struct.pack(f"<{len(dims)}q", *dims))
        for tid, dt, dims, raw in inits_spec:
            f.write(struct.pack("<III", tid, dt, len(dims)))
            if dims:
                f.write(struct.pack(f"<{len(dims)}q", *dims))
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
        for opcode, in_ids, out_id, i64_attrs in ops_spec:
            f.write(struct.pack("<II", opcode, len(in_ids)))
            if in_ids:
                f.write(struct.pack(f"<{len(in_ids)}I", *in_ids))
            f.write(struct.pack("<II", out_id, len(i64_attrs)))
            if i64_attrs:
                f.write(struct.pack(f"<{len(i64_attrs)}q", *i64_attrs))

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported {out_path}: B={batch_size} fp16={use_fp16} tensors={len(name_to_id)} inits={len(inits_spec)} ops={len(ops_spec)} size={sz_mb:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_in")
    ap.add_argument("mpsg_out")
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()
    export_mpsg(args.onnx_in, args.mpsg_out, use_fp16=not args.fp32)
