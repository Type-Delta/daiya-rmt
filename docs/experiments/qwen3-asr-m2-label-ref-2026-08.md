# Qwen3-ASR evaluation on `m2-label-ref`

Date: 2026-08-15

## Result

`Qwen/Qwen3-ASR-1.7B` is better than Gemini 3.5 Flash Lite on this sample.

Qwen also has a small CER lead over Gemini 3.7 Flash. Gemini 3.7 still wins more short clips.

Use Qwen with forced Thai language selection. Automatic language detection marked clip `#000` as Cantonese.

## Test set

The test used all 109 WAV files in `training/dataset/manual-label/m2-label-ref/audio`.

The files contain 451.159 seconds of Thai-English technical conversation. The human labels are in `ref_labels.txt`.

Each model received the same original WAV file. The test did not use the newer chunk boundaries.

The primary test transcribed each clip independently. It did not use a previous transcript or future audio.

The scorer uses Unicode NFKC, case folding, and whitespace normalization. It reports raw CER, CER without spaces, and WER-like errors.

## Scores

Lower error rates are better. The exact-match rate is higher when better.

| Model and setup | Raw micro CER | No-space micro CER | Micro WER-like | Exact match | Blank clips | CER >= 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-ASR-1.7B, forced Thai, current cleanup | **20.52%** | **19.28%** | **21.00%** | 19.27% | 0 | **2** |
| Gemini 3.5 Flash Lite, old strict-v2 prompt | 37.37% | 20.46% | 21.25% | 6.42% | 0 | 8 |
| Gemini 3.5 Flash Lite, current prompt and cleanup | 22.02% | 21.07% | 22.40% | 12.84% | 0 | 8 |
| Gemini 3.7 Flash, old strict-v2 prompt | 20.69% | 19.70% | 20.50% | **28.44%** | 1 | 6 |
| Gemini 3.7 Flash, current prompt and cleanup | 20.98% | 20.35% | 21.40% | **28.44%** | 2 | 7 |

The Qwen run beats the current Gemini 3.5 run on 47 clips. Gemini 3.5 wins 35 clips, and 27 clips tie.

The Qwen run beats the current Gemini 3.7 run on 31 clips. Gemini 3.7 wins 51 clips, and 27 clips tie.

These clip counts weight a two-second clip and a 17-second clip equally. Micro CER weights their reference lengths.

Qwen decoded a clip in 0.83 seconds on average with batches of four. This value excludes model load time.

## Current-system reuse

The Qwen evaluator reuses two deterministic functions from the current dataset pipeline:

- `normalize_thai_spacing`
- `collapse_hesitation_repeats`

These functions do not use other chunks or reference text. They changed five Qwen transcripts.

This cleanup improved no-space micro CER from 19.79% to 19.28%. It improved exact matches from 19 to 21.

The current Gemini reruns used the newer transcription rules on the original 109 clips. They did not use rolling context or new segmentation.

The table applies the same deterministic cleanup to the current Gemini outputs. The stored Gemini summaries contain the scores before this export cleanup.

## Manual transcript review

I read the reference and all three current-system outputs for 29 selected clips. The sample included known failures and late-conversation drift.

Qwen is much more consistent than Gemini 3.5. It also avoids several severe Gemini 3.7 failures.

Examples:

- `#035`: Qwen returns the exact reference after repeat cleanup. Gemini 3.5 repeats `คือ` three times.
- `#050`: Qwen keeps the full sentence and both `strategy` and `implement`. One Thai content word is wrong.
- `#065`: Qwen keeps the full long sentence. Gemini 3.7 stops after `KPI` and drops the remainder.
- `#090`: Qwen cleanup returns the exact single word `ซึ่ง`. Both Gemini models repeat the word three times.
- `#098`: Qwen returns a short Thai partial match. Gemini 3.7 hallucinates the English phrase `Feeling like`.
- `#103`: Qwen returns `เซลสมองมาทำมา`. Gemini 3.5 adds unrelated university text.
- `#107`: Qwen stays near the website-development topic. Both Gemini outputs replace more of the sentence.
- `#108`: Qwen and Gemini 3.7 are exact. Gemini 3.5 changes the sentence meaning.

Qwen does not win every clip:

- `#013`: Qwen changes spoken `budget` to Thai-like text. Gemini 3.7 keeps the English term.
- `#045`: Qwen changes `วิเคราะห์` to `เรียกเคาะ`. Gemini 3.7 is nearly exact.
- `#084`: Qwen changes `ครม.` to `คอร์รัปชั่น`. Gemini 3.7 is exact.
- `#104`: Qwen writes Thai `คอมพิวเตอร์ AI` for reference `computer AI`. The meaning is correct, but the script policy is wrong.

Qwen still fails very short, ambiguous clips. It also transliterates some English words into Thai.

## Reproduction

Install the official Qwen runtime in the repository environment:

```powershell
uv pip install --python .venv\Scripts\python.exe qwen-asr
```

Run the fixed-chunk test:

```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\python.exe lab\qwen3_asr_eval.py --batch-size 4 --language Thai
```

The test script downloads `Qwen/Qwen3-ASR-1.7B` from Hugging Face on the first run.

The official project uses the Apache-2.0 license:

- <https://github.com/QwenLM/Qwen3-ASR>
- <https://huggingface.co/Qwen/Qwen3-ASR-1.7B>

## Artifacts

- Qwen summary: `lab/artifacts/qwen3_asr/summary_20260815T010036Z_Qwen_Qwen3-ASR-1.7B_Thai.json`
- Qwen details: `lab/artifacts/qwen3_asr/details_20260815T010036Z_Qwen_Qwen3-ASR-1.7B_Thai.jsonl`
- Current Gemini 3.5 summary: `lab/artifacts/gemini_audio_ab/summary_20260815T005335Z_google_gemini_3_5_flash_lite_current_system.json`
- Current Gemini 3.7 summary: `lab/artifacts/gemini_audio_ab/summary_20260815T005335Z_google_gemini_3_7_flash_current_system.json`

## Recommendation

Use Qwen3-ASR-1.7B as the main open-model candidate for the next Daiya ASR experiment.

Keep Gemini 3.7 as a comparison or a selective second pass. It remains strong on clear short clips and English term spelling.

Do not use Qwen automatic language detection on short Thai chunks. Set the session language to Thai or Japanese.
