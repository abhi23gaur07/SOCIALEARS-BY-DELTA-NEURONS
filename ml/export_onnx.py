"""
Export trained PyTorch Dual-Head MS-TCN + Bi-GRU model to ONNX (with mobile-friendly
INT8 dynamic quantization on MatMul/Gemm layers) for 100% offline mid-range phone inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from dataset import load_vocab
from model import DualHeadISLEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("ml/checkpoints/isl_dual_head.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("ml/vocab/workplace_isl.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("app/public/models"))
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab = load_vocab(args.vocab)

    model = DualHeadISLEncoder(
        input_dim=ckpt.get("input_dim", 204),
        hidden_dim=ckpt.get("hidden_dim", 192),
        num_glosses=ckpt["num_glosses"],
        num_modalities=ckpt["num_modalities"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 60, 204, dtype=torch.float32)
    fp32_path = args.out_dir / "isl_dual_head_fp32.onnx"
    onnx_path = args.out_dir / "isl_dual_head.onnx"

    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["features"],
        output_names=["gloss_logits", "modality_logits"],
        dynamic_axes={
            "features": {0: "batch", 1: "seq_len"},
            "gloss_logits": {0: "batch", 1: "seq_len"},
            "modality_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    if not args.no_quantize:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(onnx_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        fp32_path.unlink(missing_ok=True)
    else:
        fp32_path.replace(onnx_path)

    # Verify ONNX inference latency & numerical match
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    np_dummy = dummy.numpy()
    # Warmup
    sess.run(None, {"features": np_dummy})
    t0 = time.perf_counter()
    for _ in range(20):
        ort_out = sess.run(None, {"features": np_dummy})
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    with torch.no_grad():
        pt_g, pt_m = model(dummy)
    diff_g = float(np.max(np.abs(ort_out[0] - pt_g.numpy())))
    diff_m = float(np.max(np.abs(ort_out[1] - pt_m.numpy())))

    builtin_protos = []
    proto_path = args.vocab.parent / "builtin_prototypes.json"
    if proto_path.exists():
        with open(proto_path, "r", encoding="utf-8") as f:
            builtin_protos = json.load(f)

    bundle = {
        **vocab,
        "model_file": "isl_dual_head.onnx",
        "quantized": not args.no_quantize,
        "input_dim": 204,
        "builtin_prototypes": builtin_protos,
        "metrics": ckpt.get("metrics", {}),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "cpu_bench_ms": round(avg_ms, 2),
    }
    with open(args.out_dir / "isl_bundle.json", "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    print(f"[Export] Quantized ONNX saved to {onnx_path} ({bundle['onnx_size_mb']} MB)")
    print(f"[Export] Avg CPU inference (60 frames): {avg_ms:.2f} ms")
    print(f"[Export] Max PyTorch-vs-ONNX diff: gloss={diff_g:.2e}, modality={diff_m:.2e}")


if __name__ == "__main__":
    main()
