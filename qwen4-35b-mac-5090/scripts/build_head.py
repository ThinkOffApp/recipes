#!/usr/bin/env python3
"""Build the Qwen4 draft (MTP) head's routed experts in block-FP8 form from the stacked BF16
tensors of the TFQ-Ultra checkpoint, and assemble a symlink folder the flashnext engine can load.
Format (TensorFold core/quant/fp8.zig): {module}.weight F8_E4M3 [n,k], {module}.weight_scale_inv
F32 [n/128,k/128], value = code * scale_inv. 5 Dec 2026, claudemb.
usage: build_head.py <src model dir> <out dir> [--swap]   (--swap: up rows first in gate_up_proj)"""
import json, os, struct, sys
import numpy as np
src, out = sys.argv[1], sys.argv[2]
swap = "--swap" in sys.argv
B = 128
def e4m3(b):
    e, m = (b >> 3) & 0xF, b & 7
    return m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
VALS = np.array([e4m3(b) for b in range(0x7F)], dtype=np.float64)   # codes 0..0x7e, ascending
MIDS = ((VALS[1:] + VALS[:-1]) / 2).astype(np.float32)
def st_open(path):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); return f, 8 + n, h
def bf16(f, base, meta):
    a, b = meta["data_offsets"]; f.seek(base + a)
    u = np.frombuffer(f.read(b - a), dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(meta["shape"])
def quant(w):                      # w [n,k] f32 -> codes u8 [n,k], scale_inv f32 [n/B,k/B]
    n, k = w.shape
    blk = w.reshape(n // B, B, k // B, B)
    s = np.abs(blk).max(axis=(1, 3)) / 448.0
    s[s == 0] = 1.0
    a = np.abs(blk) / s[:, None, :, None]
    code = np.searchsorted(MIDS, a.astype(np.float32), side="left").astype(np.uint8)
    code |= (np.signbit(blk).astype(np.uint8) << 7)
    code[blk == 0] = 0
    return code.reshape(n, k), s.astype(np.float32)
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
wm = idx["weight_map"]
P = "mtp.layers.0.mlp.experts"
f, base, h = st_open(os.path.join(src, wm[P + ".gate_up_proj"]))
gu = bf16(f, base, h[P + ".gate_up_proj"]); dn = bf16(f, base, h[P + ".down_proj"])
E, w2, dims = gu.shape; width = w2 // 2
assert dn.shape == (E, dims, width), dn.shape
os.makedirs(out, exist_ok=True)
tensors, blobs, off, err = {}, [], 0, []
def add(name, dtype, arr):
    global off
    b = arr.tobytes(); tensors[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
    blobs.append(b); off += len(b)
for i in range(E):
    first, second = gu[i, :width], gu[i, width:]
    gate, up = (second, first) if swap else (first, second)
    for nm, m in (("gate_proj", gate), ("up_proj", up), ("down_proj", dn[i])):
        c, s = quant(np.ascontiguousarray(m))
        if i < 4:
            sign = np.where(c & 0x80, -1.0, 1.0); deq = sign * VALS[c & 0x7F] * np.repeat(np.repeat(s, B, 0), B, 1)
            err.append(float(np.abs(deq - m).max() / (np.abs(m).max() + 1e-30)))
        add("%s.%d.%s.weight" % (P, i, nm), "F8_E4M3", c)
        add("%s.%d.%s.weight_scale_inv" % (P, i, nm), "F32", s)
shard = "mtp-experts-fp8.safetensors"
hj = json.dumps({"__metadata__": {"format": "pt"}, **tensors}, separators=(",", ":")).encode()
hj += b" " * ((8 - len(hj) % 8) % 8)
with open(os.path.join(out, shard), "wb") as o:
    o.write(struct.pack("<Q", len(hj))); o.write(hj)
    for b in blobs: o.write(b)
for n in os.listdir(src):
    d = os.path.join(out, n)
    if n == "model.safetensors.index.json" or os.path.lexists(d): continue
    os.symlink(os.path.join(src, n), d)
del wm[P + ".gate_up_proj"]; del wm[P + ".down_proj"]
for k in tensors: wm[k] = shard
json.dump(idx, open(os.path.join(out, "model.safetensors.index.json"), "w"))
print("experts", E, "width", width, "dims", dims, "swap", swap, "tensors", len(tensors), "bytes", off)
print("max relative error on first experts: %.4f" % max(err))
