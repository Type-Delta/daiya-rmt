# New Thai ASR models on `m2-label-ref`

Date: 2026-12-11

## Result

VISAI OpenSpeech is the best model tested on this sample so far, on CER and on word WER. Paxa PoopeyASR is second on CER, but on word WER it is only level with Gemini 3.7 Flash. VISAI beats Qwen3-ASR-1.7B, Gemini 3.5 Flash Lite, and Gemini 3.7 Flash by a wide margin.

The VISAI streaming model, at 320 ms or 1,040 ms look-ahead, is also better than Qwen and both Gemini models.

OpenThai2.1 ASR Edge is slightly worse than Qwen and the Gemini models.

All three new models are small ONNX models. They ran on a CPU at 0.03 to 0.24 seconds per clip.

## Models

| Name in this report | Model | Size | Weights licence |
| --- | --- | ---: | --- |
| VISAI | [`VISAI-AI/visai-openspeech-offline-flash-preview`](https://huggingface.co/VISAI-AI/visai-openspeech-offline-flash-preview), run with [its inference-server code](https://github.com/visai-ai/visai-openspeech-inference-server) | 337M | CC BY-SA 4.0 |
| PoopeyASR | [`paxalabs/paxa-poopeyasr-50m`](https://huggingface.co/paxalabs/paxa-poopeyasr-50m), fp32, through the official `paxa-poopeyasr` package (PyTorch) | 50.5M | CC BY-SA 4.0 |
| OpenThai Edge | [`iapp/OpenThai2.1-ASR-Edge-20261205`](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205), `onnx/` folder and its `edge_onnx.py` | 33M | OpenThai Community License 1.1 |

The PoopeyASR weights are gated: accept the terms on the model page before you download them. The test also ran the ungated PyThaiNLP ONNX export ([`pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx`](https://huggingface.co/pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx), fp32, through `pythaiasr`). Its text was identical to the official package on all 109 clips. Both write Latin text in lowercase, and the `text` field has no Thai word spaces. The official package gives word boundaries only in its `words` field.

VISAI has three setups: Flash (CTC greedy), Normal (attention decoder, greedy), and Performance (attention decoder, beam 4). The test ran each setup with automatic language selection and with `lang=th`.

## Test set and scoring

The test set, scorer, and cleanup are the same as in [the Qwen3-ASR report](qwen3-asr-m2-label-ref-2026-08.md):

- All 109 clips in `training/dataset/manual-label/m2-label-ref`, each transcribed independently.
- `metric()` and `aggregate()` from `lab/gemini_audio_ab_eval.py`.
- `normalize_thai_spacing` and `collapse_hesitation_repeats` applied to every prediction, including the stored Qwen and Gemini outputs.

The table below recomputes every row in the same way. Because of this, the Gemini 3.5 catastrophic-clip count is 6, not the 8 in the Qwen report.

## Scores

Lower error rates are better. "vs Qwen" counts clips where the model's CER without spaces is lower, equal, or higher than Qwen's.

| Model and setup | Raw micro CER | No-space micro CER | Micro WER-like | Exact match | Blank | CER >= 100% | vs Qwen W/T/L | Seconds per clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VISAI Normal, `lang=th` | **12.72%** | **11.96%** | **12.83%** | 24.77% | 0 | 3 | 55/31/23 | 0.19 CPU |
| VISAI Normal, auto | 12.77% | 11.98% | 12.83% | 24.77% | 0 | 3 | 55/31/23 | 0.20 CPU |
| VISAI Performance, `lang=th` | 13.07% | 12.36% | 13.10% | 24.77% | 0 | **2** | 55/31/23 | 0.22 CPU |
| VISAI Performance, auto | 13.26% | 12.51% | 13.23% | 24.77% | 0 | 3 | 55/30/24 | 0.22 CPU |
| VISAI Flash | 14.24% | 13.34% | 13.88% | 22.02% | 0 | **2** | 55/28/26 | 0.08 CPU |
| PoopeyASR, official package | 17.02% | 14.08% | 15.22% | 16.51% | 0 | **2** | 51/30/28 | 0.05 CPU |
| PoopeyASR, PyThaiNLP ONNX export | 17.02% | 14.08% | 15.22% | 16.51% | 0 | **2** | 51/30/28 | 0.24 CPU |
| Qwen3-ASR-1.7B, forced Thai | 20.50% | 19.27% | 20.98% | 19.27% | 0 | **2** | — | 0.83 GPU |
| Gemini 3.7 Flash, current prompt | 20.98% | 20.35% | 21.40% | **28.44%** | 2 | 7 | 51/27/31 | 5.94 API |
| Gemini 3.5 Flash Lite, current prompt | 22.02% | 21.07% | 22.40% | 12.84% | 0 | 6 | 35/27/47 | 6.39 API |
| OpenThai Edge, TDT head | 22.85% | 22.10% | 22.89% | 15.60% | 0 | 4 | 34/21/54 | 0.05 CPU |
| OpenThai Edge, CTC head | 23.07% | 22.14% | 23.32% | 13.76% | 0 | **2** | 32/18/59 | 0.03 CPU |

CPU times use 8 threads and one clip at a time: ONNX Runtime for VISAI, OpenThai Edge, and the PoopeyASR export, PyTorch for the official PoopeyASR package. Qwen used a GPU with batches of four. Gemini times include the network round trip. All times exclude model load.

Forcing `lang=th` on VISAI changes almost nothing.

## Word error rate

The "WER-like" column above counts every Thai character as one word. It is close to CER. For a real word-level WER, both texts were cut into words with PyThaiNLP `newmm`, after the same normalization as the CER (NFKC, case folding) and after removing spaces between Thai characters. Latin words stay whole. The 109 references have 1,388 words.

| Model and setup | No-space micro CER | Word WER (`newmm`) | Clips with WER 0 | Clips with WER >= 100% |
| --- | ---: | ---: | ---: | ---: |
| VISAI Normal, `lang=th` | **11.96%** | **16.07%** | **37** | 3 |
| VISAI Performance, `lang=th` | 12.36% | 16.64% | **37** | **2** |
| VISAI Flash | 13.34% | 17.87% | 33 | 4 |
| VISAI streaming, Flash, 1,040 ms | 12.99% | 18.16% | 32 | 5 |
| VISAI streaming, Normal, 320 ms, `lang=th` | 14.35% | 18.73% | 36 | 3 |
| VISAI streaming, Flash, 320 ms | 13.61% | 18.95% | 31 | 3 |
| VISAI streaming, Flash, 0 ms | 17.57% | 23.34% | 21 | 3 |
| Gemini 3.7 Flash, current prompt | 20.35% | 23.94% | 35 | 9 |
| PoopeyASR, official package | 14.08% | 24.14% | 30 | 5 |
| PoopeyASR, streaming | 14.89% | 26.08% | 30 | 7 |
| Gemini 3.5 Flash Lite, current prompt | 21.07% | 27.61% | 21 | 18 |
| Qwen3-ASR-1.7B, forced Thai | 19.27% | 29.47% | 27 | 8 |
| OpenThai Edge, TDT head | 22.10% | 31.84% | 20 | 9 |
| OpenThai Edge, CTC head | 22.14% | 35.30% | 18 | 9 |

VISAI leads on word WER too. PoopeyASR drops from second place on CER to the level of Gemini 3.7 on word WER. Its errors are often one wrong or missing character inside a word, which CER counts as one error but which breaks the word. Examples:

- `#014` `ผ่านการอนุมัติ` → `ผานอนุมัติ`, segmented as `ผา นอ นุ มัติ`.
- `#101` `ห้องปฏิบัติการ` → `ห้องอุดบันิการ`.
- `#049` `plan` → `แพlน`.

VISAI is correct on all three. Gemini 3.7 moves the other way: its errors are often whole dropped phrases, which cost fewer words than characters.

## Streaming

[`VISAI-AI/visai-openspeech-streaming-flash-preview`](https://huggingface.co/VISAI-AI/visai-openspeech-streaming-flash-preview) is a separate 337M checkpoint with a chunked encoder. Flash streaming (CTC) runs with 0, 320, or 1,040 ms look-ahead. Normal streaming (streaming decoder) runs with 320 ms. Each clip ran as one stream through the server's file path: the chunked encoder with its state fed forward, as in a live session. The only difference from live use is that the log-mel features for the whole clip are computed first.

PoopeyASR streaming used `transcribe(stream=True)` in the official package. Its card says text is final 640 to 1,280 ms after it is spoken.

| Setup | Look-ahead | No-space micro CER | Word WER | CER >= 100% | Compute seconds per clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| VISAI streaming, Flash | 1,040 ms | **12.99%** | **18.16%** | 5 | 0.21 |
| VISAI streaming, Flash | 320 ms | 13.61% | 18.95% | 3 | 0.40 |
| VISAI streaming, Normal, `lang=th` | 320 ms | 14.35% | 18.73% | 3 | 0.59 |
| VISAI streaming, Normal, auto | 320 ms | 14.53% | 19.24% | 5 | 0.61 |
| PoopeyASR streaming | 640 to 1,280 ms | 14.89% | 26.08% | 7 | 0.15 |
| VISAI streaming, Flash | 0 ms | 17.57% | 23.34% | 3 | 1.66 |

The average clip is 4.1 seconds, so every setup runs faster than real time on the CPU. A smaller look-ahead uses smaller chunks and more model calls, so the 0 ms setup takes the most compute.

VISAI streaming Flash at 320 ms or 1,040 ms look-ahead is still better than every offline model except VISAI offline, on CER and word WER. VISAI streaming Normal is better than every non-VISAI model on word WER, but PoopeyASR offline has a slightly lower CER (14.08% against 14.35%). The streaming setups lose 1.0 to 2.4 CER points against VISAI offline Normal. At 0 ms look-ahead the error rises sharply.

## Fillers

The reference labels are clean read: no `อ่า`, `เอ่อ`, or repeated words. VISAI and PoopeyASR write spoken fillers and repeats verbatim, for example `#045` (`เอ่อ`, `เราเราเรา`) and `#105` (`จริงจริงจริงจริง`). The CER counts these as errors.

When common fillers (`อ่า`, `เอ่อ`, `อ่ะ`, `อะ`, `เออ`) are removed from the predictions, no-space micro CER changes as follows:

| Model | Scored | Fillers removed |
| --- | ---: | ---: |
| VISAI Normal, `lang=th` | 11.96% | 11.33% |
| PoopeyASR | 14.08% | 13.03% |
| Qwen3-ASR-1.7B | 19.27% | 19.03% |
| Gemini 3.7 Flash | 20.35% | 19.95% |

Filler removal does not change the ranking. It shows that some of the remaining VISAI and PoopeyASR error is transcription style, not recognition.

## Manual transcript review

I read the reference and six outputs (VISAI Normal `lang=th`, PoopeyASR, OpenThai Edge TDT, Qwen, Gemini 3.7, Gemini 3.5) for 30 clips. These were the fixed regression clips from the Qwen report and the worst clips of VISAI and PoopeyASR.

VISAI is the most consistent model in the sample. It does well where the others fail:

- `#004` `ถ้ามองเป็น`: VISAI and PoopeyASR are exact. Both Gemini models hallucinate `Come on in`.
- `#013`: VISAI keeps `budget` and `เนาะ`. Qwen writes `บัตรเจต`.
- `#084` `ใน ครม. ก็ได้`: VISAI writes `ในครมก็ได้`. Qwen writes `คอร์รัปชั่น`.
- `#101` `แต่ห้องปฏิบัติการ AI เนี่ย`: VISAI is exact. Gemini 3.7 drops `ห้องปฏิบัติการ`.
- `#102` `คำว่าเรียนรู้ AI เนี่ย`: VISAI writes `คำว่าแหล่งเรียนรู้ ai เนี่ย`. Every other model loses the meaning.
- `#087`: VISAI writes `โครงการ ai จะได้อนุมัติ`. It misses the start but the end is correct. The other models are worse.
- In the difficult final section (`#098` to `#108`), VISAI stays on topic and keeps `server`, `AI`, and `เว็บไซต์`.

VISAI failures:

- `#048` `สมมติว่า`: VISAI writes Chinese `怎么办` in every setup, including `lang=th`. This is the only CJK output in the 109 clips.
- `#098` `คือหลักการก็คือ`: VISAI writes `พูดแล้วไง griffin`. All models fail this clip.
- `#099` `แผนปฏิบัติการนี้`: all models fail. VISAI writes `อาหารนึกออกป่ะ`.
- `#104` `computer AI`: VISAI writes `คอมพิวเตอร์ ai`, the same script error as Qwen.
- VISAI writes Latin text in lowercase (`kpi`, `server ai`). The scorer case-folds, so this does not affect the CER. A product would need casing repair.

PoopeyASR is close to VISAI on most clips. It is better than VISAI on `#048` (`สมมุติว่า`, one vowel-mark difference) and `#107` (one character from the reference). It has more broken syllables than VISAI, for example `ผลประต่อการ` (`#045`), `จ้ด้กรอนุมัติ` (`#087`), and `ห้องอุดบันิการ` (`#101`).

OpenThai Edge is fast but garbles English terms: `stratigy` and `intemplate` (`#050`), `bugs` for `budget` (`#013`), and `เค้า Google Lay` for `computer AI` (`#104`). It also hallucinates on short clips (`#090` `ซึ่ง` → `สิ้นเส้น`).

## Caveats

- The repository does not record where the test recording came from. VISAI and PoopeyASR train on GigaSpeech 2, which is crawled from YouTube. If this recording is a public video, these two models could have heard it during training.
- Only Thai-English was tested. VISAI supports Thai, English, and Chinese. PoopeyASR supports Thai and English. OpenThai Edge supports Thai. None of these models support Japanese.
- VISAI is a research preview.

## Reproduction

Use a separate Python 3.12 environment with these packages:

```powershell
uv pip install onnxruntime sentencepiece soundfile soxr numpy librosa huggingface_hub pythaiasr paxa-poopeyasr python-dotenv openai
```

The official PoopeyASR package downloads its gated weights on the first run. Set `HF_TOKEN` to a token whose account has accepted the model terms.

Download the models into `lab/models/` (this folder is git-ignored):

```powershell
hf download iapp/OpenThai2.1-ASR-Edge-20261205 --include "onnx/*" --local-dir lab/models/openthai21-asr-edge
hf download pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx --local-dir lab/models/poopeyasr-pythainlp-onnx
hf download VISAI-AI/visai-openspeech-offline-flash-preview --local-dir lab/models/visai-openspeech-offline
hf download VISAI-AI/visai-openspeech-streaming-flash-preview --local-dir lab/models/visai-openspeech-streaming
git clone --depth 1 https://github.com/visai-ai/visai-openspeech-inference-server lab/models/visai-server-src
```

Run from the repository root:

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "lab;training/processor/whisper/src"
python lab/onnx_asr_eval.py visai-normal --lang th
python lab/onnx_asr_eval.py poopey-official
python lab/onnx_asr_eval.py openthai-tdt
```

Other backends: `poopey` (PyThaiNLP export), `poopey-stream`, `openthai-ctc`, `visai-flash`, `visai-perf`, `visai-stream-flash --lookahead 0|4|13`, and `visai-stream-normal --lookahead 4`. Look-ahead is in 80 ms frames.

For the word WER table, pass the details files to `lab/asr_word_wer.py`. It needs `pythainlp`, which `paxa-poopeyasr` installs:

```powershell
python lab/asr_word_wer.py lab/artifacts/onnx_asr/details_*.jsonl lab/artifacts/qwen3_asr/details_20260815T010036Z_Qwen_Qwen3-ASR-1.7B_Thai.jsonl
``` Results go to `lab/artifacts/onnx_asr/`.

## Recommendation

Use VISAI OpenSpeech Normal as the main candidate for the next Daiya ASR experiment, for Thai-English. It has the lowest CER and word WER, and it is fast on a CPU.

For a streaming first pass, use VISAI streaming Flash at 320 ms look-ahead (13.61% CER, 18.95% word WER). It is already better than every non-VISAI model in this test, including offline ones.

PoopeyASR is the fastest model in the test, but its broken words make it a weaker choice than VISAI for text that later steps must read.

Do not use OpenThai2.1 ASR Edge for this data.

Japanese-English still needs a different model.
