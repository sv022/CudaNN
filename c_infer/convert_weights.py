"""Convert the fixed PlanesNet CUDA checkpoint to a self-describing C model file."""

import argparse
import math
import struct
from pathlib import Path


WEIGHT_COUNT = 38817
DENSE1_OFFSET = 64 * 3 * 3 * 3 + 64 + 32 * 64 * 3 * 3 + 32
DENSE1_SIZE = 288 * 64


def pack_int8(float_payload, rank, np):
    values = np.frombuffer(float_payload, dtype="<f4")
    parts = []
    offset = 0

    def add_layer(shape, conv, bias_count):
        nonlocal offset
        count = math.prod(shape)
        matrix = values[offset:offset + count].reshape(shape)
        offset += count

        axes = (1, 2, 3) if conv else (0,)
        maximum = np.max(np.abs(matrix), axis=axes)
        scales = np.where(maximum == 0.0, 1.0, maximum / 127.0).astype("<f4")
        scale_shape = (-1, 1, 1, 1) if conv else (1, -1)
        quantized = np.clip(np.rint(matrix / scales.reshape(scale_shape)),
                            -127, 127).astype(np.int8)
        parts.extend((quantized.tobytes(), scales.tobytes()))

        if bias_count:
            parts.append(values[offset:offset + bias_count].tobytes())
            offset += bias_count

    add_layer((64, 3, 3, 3), True, 64)
    add_layer((32, 64, 3, 3), True, 32)
    if rank:
        add_layer((288, rank), False, 0)
        add_layer((rank, 64), False, 64)
    else:
        add_layer((288, 64), False, 64)
    add_layer((64, 1), False, 1)
    if offset != len(values):
        raise ValueError("Unexpected float payload layout")
    return b"".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=0,
                        help="SVD rank for dense 288x64; 0 keeps the full matrix")
    parser.add_argument("--weight-bits", type=int, choices=(8, 32), default=32,
                        help="stored weight precision; biases and int8 scales stay float32")
    args = parser.parse_args()

    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("input and output paths must differ")
    if args.rank < 0 or args.rank > 64:
        parser.error("rank must be between 0 and 64")

    payload = args.checkpoint.read_bytes()
    if len(payload) != WEIGHT_COUNT * 4:
        parser.error(f"expected {WEIGHT_COUNT * 4} bytes, got {len(payload)}")
    if any(not math.isfinite(value) for (value,) in struct.iter_unpack("<f", payload)):
        parser.error("checkpoint contains non-finite values")

    np = None
    if args.rank or args.weight_bits == 8:
        try:
            import numpy as np
        except ImportError:
            parser.error("NumPy is required for SVD or int8 weights")

    float_payload = payload
    if args.rank:
        matrix = np.frombuffer(payload, dtype="<f4", count=DENSE1_SIZE,
                               offset=DENSE1_OFFSET * 4).reshape(288, 64).astype(np.float64)
        u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
        left = np.asarray(u[:, :args.rank] * singular[:args.rank], dtype="<f4")
        right = np.asarray(vt[:args.rank, :], dtype="<f4")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            parser.error("factorization produced non-finite values")

        start = DENSE1_OFFSET * 4
        end = (DENSE1_OFFSET + DENSE1_SIZE) * 4
        float_payload = payload[:start] + left.tobytes() + right.tobytes() + payload[end:]
        error = np.linalg.norm(matrix - left.astype(np.float64) @ right.astype(np.float64))
        error /= np.linalg.norm(matrix)
        print(f"Dense 288x64 rank {args.rank}, relative Frobenius error: {error:.6g}")

    if args.weight_bits == 8:
        quantized = pack_int8(float_payload, args.rank, np)
        converted = struct.pack("<4sII", b"PNW3", args.rank, len(quantized)) + quantized
    elif args.rank:
        converted = struct.pack("<4sII", b"PNW2", args.rank,
                                len(float_payload) // 4) + float_payload
    else:
        converted = struct.pack("<4sI", b"PNW1", WEIGHT_COUNT) + float_payload

    args.output.write_bytes(converted)
    print(f"Wrote {len(converted)} bytes to {args.output}")


if __name__ == "__main__":
    main()
