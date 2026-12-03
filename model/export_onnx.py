"""Export trained StructDeBERTa to ONNX, dynamically quantize to INT8, and verify FP32 parity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Dict, List

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic, shape_inference
import torch

from model.dataset import (
    MAX_PATH_SLOTS,
    encode_json_payload,
    generate_synthetic_mcp_sample,
)
from model.struct_deberta import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_BACKBONE,
    REPO_ROOT,
    StructDeBERTa,
    StructDeBERTaONNXEngine,
    StructDeBERTaONNXWrapper,
    load_struct_tokenizer,
    viterbi_decode_numpy,
)


def export_and_quantize(
    checkpoint_path: Path = REPO_ROOT / "model" / "checkpoints" / "best_struct_deberta.pt",
    output_onnx_path: Path = DEFAULT_ARTIFACTS_DIR / "struct_deberta_int8.onnx",
    parity_samples: int = 120,
    seed: int = 777,
) -> Dict[str, float]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Run `python -m model.train` first.")

    tok_dir = output_onnx_path.parent / "tokenizer"
    tokenizer = load_struct_tokenizer(
        tok_dir if tok_dir.exists() else DEFAULT_BACKBONE,
        local_files_only=tok_dir.exists(),
    )
    if not tok_dir.exists():
        output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(tok_dir))

    print(f"[ONNX Export] Loading FP32 checkpoint from {checkpoint_path}...")
    model = StructDeBERTa(
        backbone_name_or_path=DEFAULT_BACKBONE,
        local_files_only=True,
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = StructDeBERTaONNXWrapper(model).eval()

    dummy_len = 32
    dummy_ids = torch.randint(1, 1000, (1, dummy_len), dtype=torch.long)
    dummy_mask = torch.ones((1, dummy_len), dtype=torch.long)
    dummy_paths = torch.randint(0, 2048, (1, dummy_len, MAX_PATH_SLOTS), dtype=torch.long)
    dummy_feats = torch.randn((1, dummy_len, 4), dtype=torch.float32)

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_path = Path(tmpdir) / "struct_deberta_fp32.onnx"
        prep_path = Path(tmpdir) / "struct_deberta_prep.onnx"

        print("[ONNX Export] Exporting dynamic-shape FP32 ONNX graph...")
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask, dummy_paths, dummy_feats),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "path_ids", "cpp_feats"],
            output_names=["emissions", "start_transitions", "end_transitions", "transitions"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "path_ids": {0: "batch", 1: "seq"},
                "cpp_feats": {0: "batch", 1: "seq"},
                "emissions": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        fp32_mb = fp32_path.stat().st_size / (1024 * 1024)

        print("[ONNX Export] Pre-processing graph and applying dynamic INT8 quantization...")
        shape_inference.quant_pre_process(
            str(fp32_path),
            str(prep_path),
            skip_symbolic_shape=True,
        )
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(output_onnx_path),
            weight_type=QuantType.QUInt8,
        )

        int8_mb = output_onnx_path.stat().st_size / (1024 * 1024)

        # Verify parity: PyTorch FP32 vs ONNX FP32 vs ONNX INT8
        torch.set_num_threads(1)
        so_fp32 = ort.SessionOptions()
        so_fp32.intra_op_num_threads = 2
        so_fp32.inter_op_num_threads = 1
        so_fp32.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so_fp32.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        fp32_sess = ort.InferenceSession(str(fp32_path), sess_options=so_fp32, providers=["CPUExecutionProvider"])
        int8_engine = StructDeBERTaONNXEngine(onnx_path=output_onnx_path, tokenizer_path=tok_dir)

        rng = random.Random(seed)
        fp32_exact_match = 0
        int8_exact_match = 0
        total_tokens = 0

        fp32_tp = fp32_fp = fp32_fn = 0
        int8_tp = int8_fp = int8_fn = 0
        latencies_ms: List[float] = []

        # Warmup INT8 engine
        for _ in range(15):
            sample_json, _ = generate_synthetic_mcp_sample(rng, shuffle_keys=True)
            int8_engine.scan_payload(sample_json)

        for _ in range(parity_samples):
            raw_json, gt_spans = generate_synthetic_mcp_sample(rng, shuffle_keys=True)
            enc = encode_json_payload(raw_json, tokenizer, gt_spans, max_seq_len=192)

            ids_t = torch.tensor([enc.input_ids], dtype=torch.long)
            mask_t = torch.tensor([enc.attention_mask], dtype=torch.long)
            path_t = torch.tensor([enc.path_ids], dtype=torch.long)
            feat_t = torch.tensor([enc.cpp_feats], dtype=torch.float32)

            with torch.no_grad():
                pt_out = model(ids_t, mask_t, path_t, feat_t)
                pt_tags = pt_out["tags"][0]

            ort_inp = {
                "input_ids": ids_t.numpy(),
                "attention_mask": mask_t.numpy(),
                "path_ids": path_t.numpy(),
                "cpp_feats": feat_t.numpy(),
            }
            em32, st32, et32, tr32 = fp32_sess.run(None, ort_inp)
            fp32_tags, _ = viterbi_decode_numpy(em32, ort_inp["attention_mask"], st32, et32, tr32)
            fp32_seq = fp32_tags[0]

            t_start = time.perf_counter()
            em8, st8, et8, tr8 = int8_engine.session.run(None, ort_inp)
            int8_tags, _ = viterbi_decode_numpy(em8, ort_inp["attention_mask"], st8, et8, tr8)
            latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
            int8_seq = int8_tags[0]

            for pt_id, f32_id, i8_id, gold_id in zip(pt_tags, fp32_seq, int8_seq, enc.labels):
                total_tokens += 1
                if pt_id == f32_id:
                    fp32_exact_match += 1
                if pt_id == i8_id:
                    int8_exact_match += 1

                # FP32 token-F1
                if pt_id != 0 and gold_id != 0:
                    if pt_id == gold_id:
                        fp32_tp += 1
                    else:
                        fp32_fp += 1
                        fp32_fn += 1
                elif pt_id != 0:
                    fp32_fp += 1
                elif gold_id != 0:
                    fp32_fn += 1

                # INT8 token-F1
                if i8_id != 0 and gold_id != 0:
                    if i8_id == gold_id:
                        int8_tp += 1
                    else:
                        int8_fp += 1
                        int8_fn += 1
                elif i8_id != 0:
                    int8_fp += 1
                elif gold_id != 0:
                    int8_fn += 1

    latencies_ms.sort()
    fp32_p = fp32_tp / max(1, fp32_tp + fp32_fp)
    fp32_r = fp32_tp / max(1, fp32_tp + fp32_fn)
    fp32_f1 = 2 * fp32_p * fp32_r / max(1e-8, fp32_p + fp32_r)

    int8_p = int8_tp / max(1, int8_tp + int8_fp)
    int8_r = int8_tp / max(1, int8_tp + int8_fn)
    int8_f1 = 2 * int8_p * int8_r / max(1e-8, int8_p + int8_r)

    report = {
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "compression_ratio": round(fp32_mb / max(0.01, int8_mb), 2),
        "pytorch_vs_onnx_fp32_agreement": round(fp32_exact_match / max(1, total_tokens), 5),
        "pytorch_vs_onnx_int8_agreement": round(int8_exact_match / max(1, total_tokens), 5),
        "fp32_f1": round(fp32_f1, 4),
        "int8_f1": round(int8_f1, 4),
        "f1_delta": round(int8_f1 - fp32_f1, 4),
        "int8_latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "int8_latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "int8_latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
    }

    report_path = output_onnx_path.parent / "onnx_parity_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("[ONNX Export] Parity & Quantization Summary:")
    print(json.dumps(report, indent=2))

    if report["pytorch_vs_onnx_int8_agreement"] < 0.97:
        raise RuntimeError(f"INT8 token parity dropped below threshold: {report}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export StructDeBERTa to INT8 ONNX & check FP32 parity")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "model" / "checkpoints" / "best_struct_deberta.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR / "struct_deberta_int8.onnx",
    )
    parser.add_argument("--parity-samples", type=int, default=120)
    args = parser.parse_args()
    export_and_quantize(
        checkpoint_path=args.checkpoint,
        output_onnx_path=args.output,
        parity_samples=args.parity_samples,
    )


if __name__ == "__main__":
    main()
