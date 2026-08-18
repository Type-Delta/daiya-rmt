#!/usr/bin/env python
"""Evaluate Qwen3-ASR on the same isolated clips as gemini_audio_ab_eval.py."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch
from qwen_asr import Qwen3ASRModel

from daiya_whisper_pipeline.export import collapse_hesitation_repeats, normalize_thai_spacing
from gemini_audio_ab_eval import DEFAULT_DATASET, aggregate, labels, metric


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts" / "qwen3_asr")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--language", default=None, help="Qwen language name, e.g. Thai; auto-detect when omitted")
    parser.add_argument("--context", default="")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    references = labels(args.dataset / "ref_labels.txt")
    audio_paths = sorted((args.dataset / "audio").glob("*.wav"))
    if args.limit:
        audio_paths = audio_paths[: args.limit]
    if len(audio_paths) > len(references):
        raise ValueError(f"Only {len(references)} references for {len(audio_paths)} clips")

    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        max_inference_batch_size=args.batch_size,
        max_new_tokens=256,
    )
    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for offset in range(0, len(audio_paths), args.batch_size):
        batch = audio_paths[offset : offset + args.batch_size]
        batch_started = time.perf_counter()
        results = model.transcribe(
            audio=[str(path) for path in batch],
            context=[args.context] * len(batch),
            language=[args.language] * len(batch) if args.language else None,
        )
        elapsed = (time.perf_counter() - batch_started) / len(batch)
        for index, (path, result) in enumerate(zip(batch, results), start=offset):
            raw_prediction = result.text.strip()
            prediction = collapse_hesitation_repeats(normalize_thai_spacing(raw_prediction))
            reference = references[index]
            rows.append({
                "index": index,
                "audio": str(path),
                "reference": reference,
                "prediction": prediction,
                "raw_prediction": raw_prediction,
                "detected_language": result.language,
                "elapsed_seconds": elapsed,
                "status": "ok",
                "metrics": metric(reference, prediction),
            })
        print(f"Processed {len(rows)}/{len(audio_paths)}", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = args.model.replace("/", "_").replace("\\", "_")
    language = args.language or "auto"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / f"details_{stamp}_{safe_model}_{language}.jsonl"
    summary_path = args.output_dir / f"summary_{stamp}_{safe_model}_{language}.json"
    details_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "model": args.model,
        "language": args.language,
        "context": args.context,
        "postprocessing": ["normalize_thai_spacing", "collapse_hesitation_repeats"],
        "independent_clips": True,
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": aggregate(rows),
        "details_path": str(details_path.resolve()),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
