#!/usr/bin/env python3
"""Widen a v2 or v3 network to a larger hidden layer without changing its evaluation.

    python tools/resize_net.py net/endgame-v2.nnue net/endgame-v3.nnue --hidden 256

The new hidden units get all-zero weights and biases, so they are always 0 after the
activation (clipped ReLU or SCReLU) and the engine evaluates every position exactly as with the original network. This is a
placeholder that lets the engine build (and datagen run) with a new `H` before a network of
that size has been trained. It is not a good starting point for training: the zero units get
no gradient, so train the wider network from scratch (without --init).

Needs only the Python standard library.
"""
import argparse
import struct
import sys

HEADERS = {b"ENN2": 16, b"ENN3": 20}  # v3 adds a u32 flags field, copied unchanged
BUCKET_INPUTS = 768


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--hidden", type=int, required=True, help="new hidden layer size")
    args = ap.parse_args()

    data = open(args.src, "rb").read()
    if data[:4] not in HEADERS:
        sys.exit("not a v2/v3 network file (convert v1 files with tools/convert_net.py first)")
    HEADER = HEADERS[data[:4]]
    h, kb, ob = struct.unpack("<III", data[4:16])
    new_h = args.hidden
    if new_h < h:
        sys.exit(f"network already has {h} hidden units; this tool only widens")
    inputs = BUCKET_INPUTS * kb
    expected = HEADER + 2 * (inputs * h + h + ob * 2 * h) + 4 * ob
    if len(data) != expected:
        sys.exit(f"bad file size {len(data)} (expected {expected})")

    pad = b"\x00\x00" * (new_h - h)  # i16 zeros
    pos = HEADER
    out = bytearray(data[:4] + struct.pack("<III", new_h, kb, ob) + data[16:HEADER])
    # ft_w: one row of h i16 per input feature.
    for _ in range(inputs):
        out += data[pos : pos + 2 * h] + pad
        pos += 2 * h
    # ft_b
    out += data[pos : pos + 2 * h] + pad
    pos += 2 * h
    # out_w: per output bucket, h weights for the side to move then h for the other side.
    for _ in range(ob):
        for _half in range(2):
            out += data[pos : pos + 2 * h] + pad
            pos += 2 * h
    # out_b (i32 per bucket) is unchanged.
    out += data[pos : pos + 4 * ob]
    pos += 4 * ob
    assert pos == len(data)
    want = HEADER + 2 * (inputs * new_h + new_h + ob * 2 * new_h) + 4 * ob
    assert len(out) == want
    open(args.dst, "wb").write(out)
    print(f"wrote {args.dst}: {h} -> {new_h} hidden units ({len(out)} bytes), evaluation unchanged")


if __name__ == "__main__":
    main()
