#!/usr/bin/env python
"""Word-level WER for details_*.jsonl files written by the m2-label-ref evaluators.

Both texts get the scorer's normalization (NFKC, case folding), lose spaces between Thai characters, and are cut into
words with PyThaiNLP newmm; Latin words stay whole. Predictions get the same cleanup as the evaluators.

Run with PYTHONPATH="lab;training/processor/whisper/src"; needs pythainlp.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import re
import unicodedata

from pythainlp.tokenize import word_tokenize

from daiya_whisper_pipeline.export import collapse_hesitation_repeats, normalize_thai_spacing
from gemini_audio_ab_eval import aggregate, metric


def words(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()
    text = re.sub(r"(?<=[฀-๿]) (?=[฀-๿])", "", text)
    return [w for w in word_tokenize(text, engine="newmm") if w.strip()]


def edits(a: list[str], b: list[str]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("details", nargs="+", help="details_*.jsonl files (globs are expanded)")
    args = parser.parse_args()

    paths = [Path(p) for pattern in args.details for p in sorted(glob.glob(pattern))]
    print("| run | no-space micro CER | word WER | clips WER 0 | clips WER >= 100% |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for path in paths:
        rows = []
        for row in map(json.loads, path.open(encoding="utf-8")):
            prediction = collapse_hesitation_repeats(normalize_thai_spacing((row.get("prediction") or "").strip()))
            rows.append({**row, "prediction": prediction, "metrics": metric(row["reference"], prediction)})
        per = [(edits(words(r["reference"]), words(r["prediction"])), len(words(r["reference"]))) for r in rows]
        wer = sum(e for e, _ in per) / sum(n for _, n in per)
        cer = aggregate(rows)["micro_cer_no_space"]
        name = path.stem.removeprefix("details_")
        print(f"| {name} | {cer:.2%} | {wer:.2%} | {sum(e == 0 for e, _ in per)} | {sum(e >= n for e, n in per)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
