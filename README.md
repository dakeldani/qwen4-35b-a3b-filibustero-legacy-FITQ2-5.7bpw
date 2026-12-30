<h1 align="center">qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw</h1>

<p align="center">
  <sub>by <a href="https://x.com/dakeldani">dakeldani</a></sub>
  <br>
  <sub><b>Recipe v1.0.0</b> · 2026-12-30</sub>
  <br><br>
  <a href="https://github.com/sponsors/dakeldani" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/dakeldani" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow dakeldani on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <br><br>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="#key-optimizations"><img src="https://img.shields.io/badge/CUDA-13.0_%7C_DGX_Spark_(sm__121)-76B900.svg" alt="CUDA 13.0 DGX Spark sm_121" /></a>
  <a href="#performance"><img src="https://img.shields.io/badge/Context-512K_Default_%7C_FITQ2_KV-orange.svg" alt="Context 512K Default, FITQ2 KV" /></a>
</p> 

![filibustero-legacy](./assets/filibustero-legacy-banner.webp)

> **For AI agents:** Read [`AGENTS.md`](./AGENTS.md) before setting up or serving this recipe. It contains the full prep-to-serve runbook, patch discipline, validation commands, and failure table.

Serving recipe for the default weight **https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw** on the pinned `0xWhiteMage/TensorFold` CUDA engine (`eefe98f7`, branch `serve/kearuga-qwen4-fitq2-dflash2`). Target: NVIDIA GB10, CUDA 13.0.

## Model

`filibustero-legacy` is the mainframe-COBOL documentation variant of the Apache-2.0 open-weight Filibustero line. It starts from the v2 abliterated `Qwen/Qwen4-35B-A3B` base and adds a COBOL documentation LoRA SFT (r16/α32/0.05, lr 3e-5, 1 epoch, 324 documentation + 36 replay rows) for plain-language documentation and program specifications — **not** COBOL→modern-language conversion. Outputs are best-effort documentation; verify them before acting on them.

- **Base:** `Qwen/Qwen4-35B-A3B` @ `c06f0c19d9411aba77f8d5948f69ae825c7161cb`, Apache-2.0. `Qwen4MoeForConditionalGeneration` — 40-layer hybrid-attention MoE (30 GatedDeltaNet linear-attention + 10 QSA full-attention), 256 routed experts + shared, 2048 hidden, vocab 248320, with MTP layer, vision tower, and ngram embedding table.
- **Quantization:** FITQ 2.0 5.70 bpw (predicted 5.6998), 14 shards, 46.795 GB on disk (46,794,806,621 B), 23.866 GiB text GPU weights, native TP=1/2/4, block-128 dynamic A8 activation quantization. Healing: 60 steps, `alpha=0.75`, best val_kl 0.01769 (-3.194% vs B0 0.018274).
- **`fitq verify`:** PASS — 32,468 payload hashes, 193,463,152 FP32/FP16 scales finite, `source_files` verified (9 files), tokenizer ok, native TP=1/2/4. Forward KL mean 0.015970 (≤0.06 PASS), top-1 match 95.72%, PPL 2.5093 → 2.5036 (−0.227%) on 84 held-out docs / 91,807 scored tokens.
- **Gates:** LegacyCodeBench mean 87.08 / 194 passed (>86.89 / >187 PASS) · held-out documentation set 82.09 (>81.92 PASS) · retention min cosine 0.991023 (≥0.985 PASS) · KL to stock 0.189636 (≤0.20 PASS).

Full card: https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw

## What is staged

| Item | Path |
|---|---|
| Recipe | this repo |
| Pinned engine + 2 patches | `TensorFold/` @ `eefe98f7`, `patches/*.patch`, `patches/apply.sh` |
| Engine binary | `TensorFold/zig-out/native/bin/tensorfold-native` |
| Grammar shared library | `TensorFold/zig-out/native/lib/libtfgrammar.so` (3.0 MB) |
| Verified tokenizer assets | `TensorFold/zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/{tokenizer.json,chat_template.jinja}` (SHA-256 verified) |
| FITQ2 pack (44G, 5.70 bpw) | `models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw` ← [https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw](https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw) |
| DFlash2 drafter (0.74G) | `models/dflash2-radixark-bf16` |
| Environment | `.env` (`HOST=0.0.0.0`, `PORT=9000`, `MODEL_NAME=tofu`, `TF_QWEN4_DFLASH_VOCAB=0`) |

Default context: `MODE=balanced` serves `PARALLEL=4` with `CONTEXT=524288` (512K); `MODE=single` and `MODE=math` serve `PARALLEL=1` with the model's full `CONTEXT=1048576` (1M). Qwen4 uses 23,680 B/token/stream of KV+index state, so 4 streams at 512K need ~49.7 GiB KV plus 43.6 GiB weights and ~0.74 GiB drafter (~94 GiB before activation scratch, inside GB10's ~109.5 GiB admission grant), while 1 stream at 1M needs ~23.1 GiB KV (~67.5 GiB total). Override by setting `CONTEXT=<tokens>` in `.env`.

## Setup (from scratch)

1. Clone this repo (`https://github.com/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw`) into your serving directory.
2. Install Zig 0.17.0 and put `zig` on `PATH`.
3. Clone `https://github.com/0xWhiteMage/TensorFold` (`-b serve/kearuga-qwen4-fitq2-dflash2`) into `TensorFold/` and check out `eefe98f7`.
4. Apply the recipe patches (`patches/apply.sh` → `0001-qwen4-allow-root-use-cache.patch` + `0002-qwen4-cuda-fq4p5.patch`) and build:

   ```bash
   cd TensorFold && zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
   ```

   CUDA kernel codegen takes ~10 min; run it detached.
5. Fetch `tokenizer.json` and `chat_template.jinja` from `Qwen/Qwen4-35B-A3B/tokenizer-compat/` and verify both SHA-256 hashes from `tensorfold/tokenizers/qwen4-ultra/MANIFEST.sha256`, then copy into `TensorFold/zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/`. Also copy both files into `models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw/` so the engine's tokenizer loader takes the direct path and skips its `tokenizer_config.json` digest pin (which otherwise disagrees with the FITQ manifest's `source_files` hash).
6. Build `libtfgrammar.so` from xgrammar v0.2.8 + dlpack @ `bbd2f4d3` with `zig build grammar -Dxgrammar=<xgrammar checkout>`.
7. Download the default weight from https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw and the drafter:

   ```bash
   hf download dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw --local-dir models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw
   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2-radixark-bf16
   ```

   Then verify: `python -m fitq.cli verify models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw` (requires the `fitq` package).
8. Copy `.env.example` to `.env`, set `TF_QWEN4_DFLASH_VOCAB=0` and a non-empty `TENSORFOLD_API_KEY` for non-loopback binds, then `./serve.sh`. There is **no dry-run flag**: `serve.sh` validates inputs and `exec`s `tensorfold-native` directly.

## Validation (2026-12-30, NVIDIA GB10)

- `fitq verify`: PASS — 32,468 tensors, 193,463,152 scales, 5.70 bpw, 46.795 GB (46,794,806,621 B), manifest `6dfa29bd…`, 415 `fq4p5` tensors.
- `/v1/models`: `{"id": "tofu", ...}`; `POST /v1/chat/completions` reply `"ready"` (30 prompt tokens, 2 completion tokens, 0 reasoning tokens with `chat_template_kwargs: {"enable_thinking": false}`).
- Server loaded in 28.1s with 131072 context, 4 lanes, DFlash2 + copy drafts, prompt cache; existing patches `0001`/`0002` and `TF_QWEN4_DFLASH_VOCAB=0` sufficed.

## sparkDash benchmarks (2026-12-30, NVIDIA GB10, port 9000)

sparkDash v2.95.0, greedy temp 0, thinking off for decode/prefill, 256 new tokens, 131072 context.

### Decode (aggregate tok/s)

| Prompt | c1 | c2 | c4 | c8 |
|---|---:|---:|---:|---:|
| prose | 65.24 | 71.63 | 107.65 | 106.62 |
| code | 72.42 | 71.81 | 107.76 | 106.44 |
| structured | 72.94 | 69.52 | 105.87 | 104.86 |
| json | 93.91 | 68.53 | 102.59 | 100.66 |

### Prefill (2 passes)

| Target tokens | Pass 1 tok/s | TTFT ms | Pass 2 tok/s | TTFT ms |
|---:|---:|---:|---:|---:|
| 4096 | 3580 | 1303 | 3587 | 1302 |
| 16384 | 3487 | 4858 | 3486 | 4859 |
| 32768 | 3347 | 9951 | 3348 | 9946 |
| 65536 | 3092 | 21355 | 3089 | 21375 |

### Quality (completed, 1038 / 1038 items; `track` excluded)

| Category | Passed / Total | Pct | 95% CI | Note |
|---|---:|---:|---|---|
| qa | 145 / 150 | 96.7 | 92.4–98.6 | |
| reason | 200 / 200 | 100 | 98.1–100 | |
| arith | 175 / 200 | 96.7 | 93.0–98.5 | budget-limited (long chains) |
| gsm8k | 186 / 188 | 98.9 | 96.2–99.7 | |
| mmlupro | 219 / 300 | 85.9 | 81.1–89.6 | budget-limited |

Combined over those five categories: 925 / 1038 (89.1%).

## Known failure modes

| Error | Cause / fix |
|---|---|
| `Qwen4 CUDA refused use_cache: UnsupportedQwen4` | Pack's `transformers 5.26.0` config carries root `use_cache`; apply `0001`. |
| `UnsupportedFitqCode` / `Fq4p5` kernel code 13 | Pinned engine predates `fq4p5` (483 tensors in this pack); apply `0002`. |
| `Qwen4 CUDA refused native load: Qwen4StateRange` | Default `TF_QWEN4_DFLASH_VOCAB=98592` copies a pruned head out of `e.model.head.weight` (4 bytes for this FITQ2 pack). Set `TF_QWEN4_DFLASH_VOCAB=0`. |
| `Qwen4 CUDA refused DFlash2 config.json: UnsupportedQwen4` | Empty/missing `DRAFTER_DIR`; point it at the real DFlash2 drafter. |
| `tokenizer_config.json` digest mismatch | Engine pin vs FITQ manifest hash; copy the engine's verified `tokenizer.json` + `chat_template.jinja` into the pack dir. |

See `AGENTS.md` for the full prep-to-serve agent runbook.

## Attributions

- Base model: `Qwen/Qwen4-35B-A3B` (Qwen, Apache-2.0)
- Serving engine: `0xWhiteMage/TensorFold` @ `eefe98f7` (0xWhiteMage)
- Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` (RadixArk)
- Grammar: xgrammar v0.2.8 + dlpack (pinned revisions)
- Quantization: FITQ 2.0 (`fitq`); pack and COBOL documentation SFT by dakeldani
- Benchmarks: sparkDash v2.95.0
- Recipe: dakeldani
