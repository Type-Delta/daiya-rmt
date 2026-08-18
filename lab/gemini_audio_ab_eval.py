#!/usr/bin/env python
"""Score an OpenRouter audio model against m2-label-ref human transcripts.

Each clip is transcribed independently so a model cannot benefit from a prior
human or model label.  Run once per candidate model and compare the summaries.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
import unicodedata
import wave

from dotenv import load_dotenv
from openai import OpenAI


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "training" / "dataset" / "manual-label" / "m2-label-ref"
PROMPT = """Transcribe only the speech audible in this audio clip. Return only the transcript text, with no labels, explanation, Markdown, or quotes.

The speech may mix Thai and English. Preserve language switching and English technical terms. Do not translate, summarize, invent content, or expand abbreviations. Produce a clean transcript: remove stutters, filler repetitions, and abandoned false starts, but retain meaningful repetition. Write Thai continuously except at natural phrase boundaries."""


def labels(path: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    current: int | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"#(\d+)\s+\|", line)
        if match:
            current = int(match.group(1))
        elif current is not None and line.strip() and not line.startswith("#"):
            result[current] = line.strip()
            current = None
    return result


def normal(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def tokens(text: str) -> list[str]:
    # A Thai character-grapheme / Latin-word unit gives a useful Thai-spacing-
    # tolerant WER-like measure; CER-without-spaces is the primary metric.
    text = normal(text)
    result: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace() or unicodedata.category(char)[0] in {"P", "S"}:
            index += 1
        elif char.isascii() and (char.isalpha() or char.isdigit()):
            start = index
            while index < len(text) and text[index].isascii() and (text[index].isalpha() or text[index].isdigit()):
                index += 1
            result.append(text[start:index])
        else:
            unit = [char]
            index += 1
            while index < len(text) and unicodedata.category(text[index]).startswith("M"):
                unit.append(text[index])
                index += 1
            result.append("".join(unit))
    return result


def distance(reference: list[str] | str, hypothesis: list[str] | str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, item in enumerate(reference, 1):
        current = [row]
        for col, other in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[col] + 1, previous[col - 1] + (item != other)))
        previous = current
    return previous[-1]


def metric(reference: str, prediction: str) -> dict[str, float | int | bool]:
    ref, hyp = normal(reference), normal(prediction)
    ref_compact, hyp_compact = ref.replace(" ", ""), hyp.replace(" ", "")
    ref_tokens, hyp_tokens = tokens(ref), tokens(hyp)
    cer_edit = distance(ref, hyp)
    compact_edit = distance(ref_compact, hyp_compact)
    wer_edit = distance(ref_tokens, hyp_tokens)
    return {
        "exact_match": ref == hyp,
        "cer_edit": cer_edit,
        "cer_reference_length": len(ref),
        "cer": cer_edit / max(1, len(ref)),
        "cer_no_space_edit": compact_edit,
        "cer_no_space_reference_length": len(ref_compact),
        "cer_no_space": compact_edit / max(1, len(ref_compact)),
        "wer_like_edit": wer_edit,
        "wer_like_reference_length": len(ref_tokens),
        "wer_like": wer_edit / max(1, len(ref_tokens)),
    }


def audio_payload(path: Path, *, max_seconds: float | None = None) -> str:
    if max_seconds is None:
        data = path.read_bytes()
    else:
        # Dataset clips are WAV files. Preserve their headers while trimming the
        # look-ahead context so the API receives a normal self-contained WAV.
        from io import BytesIO

        with wave.open(str(path), "rb") as source:
            frames = min(source.getnframes(), int(source.getframerate() * max_seconds))
            params = source.getparams()
            raw_frames = source.readframes(frames)
        buffer = BytesIO()
        with wave.open(buffer, "wb") as output:
            output.setparams(params)
            output.writeframes(raw_frames)
        data = buffer.getvalue()
    return base64.b64encode(data).decode("ascii")


def transcribe(
    audio_path: Path,
    lookahead_path: Path | None,
    model: str,
    timeout: float,
    attempts: int,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    lookahead_seconds: float,
) -> tuple[str, float]:
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=os.getenv("DAIYA_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        timeout=timeout,
        default_headers={"HTTP-Referer": os.getenv("DAIYA_OPENROUTER_SITE_URL", "http://localhost"), "X-Title": "Daiya-RMT AB evaluation"},
    )
    content = audio_payload(audio_path)
    parts: list[dict[str, object]] = [
        {"type": "text", "text": user_prompt},
        {"type": "input_audio", "input_audio": {"data": content, "format": "wav"}},
    ]
    if lookahead_path is not None and lookahead_seconds > 0:
        parts.extend(
            [
                {"type": "text", "text": "The following audio is continuity context only. Do not transcribe, repeat, or complete it; output text only for the first audio clip."},
                {"type": "input_audio", "input_audio": {"data": audio_payload(lookahead_path, max_seconds=lookahead_seconds), "format": "wav"}},
            ]
        )
    started = time.perf_counter()
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=512,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": parts},
                ],
            )
            return (response.choices[0].message.content or "").strip().strip('"'), time.perf_counter() - started
        except Exception:
            if attempt + 1 == attempts:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def aggregate(rows: list[dict[str, object]]) -> dict[str, float | int]:
    ok = [row for row in rows if row["status"] == "ok"]
    def total(key: str) -> int: return sum(int(row["metrics"][key]) for row in ok)  # type: ignore[index]
    return {
        "clips": len(rows), "scored": len(ok), "failures": len(rows) - len(ok),
        "exact_match_rate": sum(bool(row["metrics"]["exact_match"]) for row in ok) / max(1, len(ok)),  # type: ignore[index]
        "mean_cer": sum(float(row["metrics"]["cer"]) for row in ok) / max(1, len(ok)),  # type: ignore[index]
        "micro_cer": total("cer_edit") / max(1, total("cer_reference_length")),
        "mean_cer_no_space": sum(float(row["metrics"]["cer_no_space"]) for row in ok) / max(1, len(ok)),  # type: ignore[index]
        "micro_cer_no_space": total("cer_no_space_edit") / max(1, total("cer_no_space_reference_length")),
        "mean_wer_like": sum(float(row["metrics"]["wer_like"]) for row in ok) / max(1, len(ok)),  # type: ignore[index]
        "micro_wer_like": total("wer_like_edit") / max(1, total("wer_like_reference_length")),
        "mean_elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in ok) / max(1, len(ok)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "lab" / "artifacts" / "gemini_audio_ab")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--user-prompt", default="Transcribe the attached audio. Output the transcript text only.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--lookahead-seconds", type=float, default=0.0)
    parser.add_argument("--run-label", default="")
    args = parser.parse_args()
    load_dotenv(REPO_ROOT / "training" / "processor" / "whisper" / ".env")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is required")
    system_prompt = args.system_prompt_file.read_text(encoding="utf-8").strip() if args.system_prompt_file else PROMPT
    labels_by_index = labels(args.dataset / "ref_labels.txt")
    jobs = [(index, path, labels_by_index[index]) for index, path in enumerate(sorted((args.dataset / "audio").glob("*.wav"))) if index in labels_by_index]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = re.sub(r"[^A-Za-z0-9]+", "_", args.model).strip("_")
    safe_label = re.sub(r"[^A-Za-z0-9]+", "_", args.run_label).strip("_")
    run_suffix = f"_{safe_label}" if safe_label else ""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / f"details_{stamp}_{safe_model}{run_suffix}.jsonl"
    summary_path = args.output_dir / f"summary_{stamp}_{safe_model}{run_suffix}.json"
    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                transcribe,
                audio,
                jobs[position + 1][1] if args.lookahead_seconds > 0 and position + 1 < len(jobs) else None,
                args.model,
                args.timeout,
                args.attempts,
                system_prompt,
                args.user_prompt,
                args.temperature,
                args.lookahead_seconds,
            ): (index, audio, reference)
            for position, (index, audio, reference) in enumerate(jobs)
        }
        for completed, future in enumerate(as_completed(futures), 1):
            index, audio, reference = futures[future]
            try:
                prediction, elapsed = future.result()
                rows.append({"status": "ok", "index": index, "file_name": audio.name, "reference": reference, "prediction": prediction, "elapsed_seconds": elapsed, "metrics": metric(reference, prediction)})
            except Exception as exc:
                rows.append({"status": "failed", "index": index, "file_name": audio.name, "reference": reference, "error": repr(exc)})
            print(f"{args.model}: {completed}/{len(jobs)}", flush=True)
    rows.sort(key=lambda row: int(row["index"]))
    with details_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"model": args.model, "run_label": args.run_label, "started_at": stamp, "system_prompt": system_prompt, "user_prompt": args.user_prompt, "temperature": args.temperature, "lookahead_seconds": args.lookahead_seconds, "independent_clips": True, "metrics": aggregate(rows), "details_path": str(details_path)}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
