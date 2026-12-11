#!/usr/bin/env python
"""Evaluate CPU ONNX Thai ASR models on the same isolated clips as qwen3_asr_eval.py.

Backends (model files go in lab/models/, see --models-dir):
  openthai-tdt, openthai-ctc   iapp/OpenThai2.1-ASR-Edge-20261205 (onnx/ folder + its edge_onnx.py)
  poopey                       pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx (needs the pythaiasr package)
  poopey-official, -stream     paxalabs/paxa-poopeyasr-50m, gated (needs paxa-poopeyasr and an HF_TOKEN with access)
  visai-flash|normal|perf      VISAI-AI/visai-openspeech-offline-flash-preview + its inference-server source
  visai-stream-flash|normal    VISAI-AI/visai-openspeech-streaming-flash-preview + the same server source

Run with PYTHONPATH="lab;training/processor/whisper/src" so the shared scoring and cleanup import.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import soundfile as sf

from daiya_whisper_pipeline.export import collapse_hesitation_repeats, normalize_thai_spacing
from gemini_audio_ab_eval import DEFAULT_DATASET, aggregate, labels, metric

VISAI_OFFLINE, VISAI_STREAM = "visai-openspeech-offline", "visai-openspeech-streaming"
VISAI_SETUPS = {  # backend -> (model folder in --models-dir, engine mode, decode)
    "visai-flash": (VISAI_OFFLINE, "ctc", "greedy"),
    "visai-normal": (VISAI_OFFLINE, "decoder", "greedy"),
    "visai-perf": (VISAI_OFFLINE, "decoder", "beam"),
    "visai-stream-flash": (VISAI_STREAM, "ctc-stream", "greedy"),   # --lookahead 0, 4 or 13 (80 ms frames)
    "visai-stream-normal": (VISAI_STREAM, "dec-stream", "greedy"),  # lookahead 4 only
}


def load_backend(name: str, models: Path, threads: int, lang: str | None, lookahead: int | None):
    """Return (transcribe(samples) -> str, model id)."""
    if name.startswith("openthai-"):
        sys.path.insert(0, str(models / "openthai21-asr-edge" / "onnx"))
        from edge_onnx import EdgeASR

        asr = EdgeASR(str(models / "openthai21-asr-edge" / "onnx"), head=name.split("-")[1], threads=threads)
        return asr.transcribe, "iapp/OpenThai2.1-ASR-Edge-20261205"
    if name == "poopey":
        from pythaiasr.paxa_poopeyasr import PaxaPoopeyASR

        asr = PaxaPoopeyASR(str(models / "poopeyasr-pythainlp-onnx"), device="cpu", precision="fp32", num_threads=threads)
        return asr.transcribe, "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx (fp32)"
    if name in ("poopey-official", "poopey-stream"):
        import poopeyasr
        import torch

        torch.set_num_threads(threads)
        asr = poopeyasr.load(weights="fp32", device="cpu")
        stream = name == "poopey-stream"
        return (lambda x: asr.transcribe(x, stream=stream)["text"]), "paxalabs/paxa-poopeyasr-50m (fp32, PyTorch)"
    if name in VISAI_SETUPS:
        sys.path.insert(0, str(models / "visai-server-src"))
        from speech_server.runtime import Engine

        folder, mode, decode = VISAI_SETUPS[name]
        engine = Engine(str(models / folder), device="cpu", precision="fp32", threads=threads, mode=mode,
                        decode=decode, lang=lang, batch_size=1, lookahead=lookahead)
        return (lambda x: engine.transcribe([x])[0]["text"]), f"VISAI-AI/{folder}-flash-preview"
    raise ValueError(f"unknown backend {name!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["openthai-tdt", "openthai-ctc", "poopey", "poopey-official", "poopey-stream",
                                            *VISAI_SETUPS])
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).parent / "models")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts" / "onnx_asr")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--lang", default=None, help="VISAI decoder language (th, en, zh); auto when omitted")
    parser.add_argument("--lookahead", type=int, help="VISAI streaming look-ahead in 80 ms frames")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    references = labels(args.dataset / "ref_labels.txt")
    audio_paths = sorted((args.dataset / "audio").glob("*.wav"))[: args.limit]
    transcribe, model_id = load_backend(args.backend, args.models_dir, args.threads, args.lang, args.lookahead)

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for index, path in enumerate(audio_paths):
        samples, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and samples.ndim == 1, path
        clip_started = time.perf_counter()
        raw_prediction = transcribe(samples).strip()
        elapsed = time.perf_counter() - clip_started
        prediction = collapse_hesitation_repeats(normalize_thai_spacing(raw_prediction))
        rows.append({
            "index": index,
            "audio": str(path),
            "reference": references[index],
            "prediction": prediction,
            "raw_prediction": raw_prediction,
            "elapsed_seconds": elapsed,
            "status": "ok",
            "metrics": metric(references[index], prediction),
        })
    total = time.perf_counter() - started

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = args.backend + (f"_{args.lang}" if args.lang else "") + (f"_la{args.lookahead}" if args.lookahead is not None else "")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / f"details_{stamp}_{tag}.jsonl"
    details_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {
        "backend": args.backend,
        "model": model_id,
        "lang": args.lang,
        "lookahead_frames": args.lookahead,
        "device": f"cpu, {args.threads} threads",
        "postprocessing": ["normalize_thai_spacing", "collapse_hesitation_repeats"],
        "independent_clips": True,
        "elapsed_seconds": total,
        "metrics": aggregate(rows),
        "details_path": str(details_path.resolve()),
    }
    (args.output_dir / f"summary_{stamp}_{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
