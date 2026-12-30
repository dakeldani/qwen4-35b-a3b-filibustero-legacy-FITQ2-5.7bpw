# Agent runbook — filibustero-legacy FITQ2 Qwen4 TensorFold recipe

This directory is a **serving recipe**, not a deployed lane. Agents preparing or running it must leave any existing gateway config, lane profiles, and live lanes alone unless explicitly told to change them. There is no dry-run mode: `serve.sh` validates inputs and then `exec`s `tensorfold-native` directly.

## Ground rules

1. **Report before changing config or deploying.** Editing files, applying patches, building, and serving are separate steps — report the diff and wait for the go-ahead on each.
2. **No lane config.** Do not run `add-tofu-llm` or create lane YAML files unless explicitly asked.
3. **Patches over direct edits.** Every change to the pinned `0xWhiteMage/TensorFold` checkout goes in a numbered `.patch` file in `patches/`, applied with `git -C TensorFold apply …`. Do not edit tracked files in the engine checkout in place.
4. **Detached long jobs.** Engine builds and weight downloads take minutes to hours. Start them detached (`setsid nohup … > <log> 2>&1; echo $? > <rc>`) so the session returns; poll the `.rc` file and log size. `pgrep -f` matches its own command line — check the process name or the log instead.
5. **API key on non-loopback binds.** `HOST=0.0.0.0` requires `TENSORFOLD_API_KEY` exported before `./serve.sh`. Never write the key into `.env`, logs, or committed files.
6. **Writing anything published under dakeldani's name** (model cards, READMEs, announcements, posts): run the `humanizer` skill with dani's writing sample first, and keep published docs free of local machine names and local paths.

## Inputs (verified)

- Default weight: https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw → `models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw` (44G, 5.70 bpw, 32,468 tensors, 193,463,152 scales; `fitq verify` PASS; manifest sha256 `6dfa29bd…`; 415 `fq4p5` tensors).
- Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` (0.74G) → `models/dflash2-radixark-bf16`.
- Pinned engine: `0xWhiteMage/TensorFold` @ `eefe98f7` (branch `serve/kearuga-qwen4-fitq2-dflash2`), detached.
- Toolchain: Zig 0.17.0, CUDA 13 (`nvcc`).
- Tokenizer: `Qwen/Qwen4-35B-A3B/tokenizer-compat/{tokenizer.json,chat_template.jinja}`, SHA-256 verified against the engine's `tensorfold/tokenizers/qwen4-ultra/MANIFEST.sha256`; copy into `TensorFold/zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/` **and** into the pack directory.
- Grammar (optional, required for `tool_choice: "required"`): `libtfgrammar.so` built from xgrammar v0.2.8 + dlpack @ `bbd2f4d3`.
- Hardware: NVIDIA DGX Spark GB10 (`sm_121`), CUDA 13.0.

## Engine patches

| Patch | Why |
|---|---|
| `0001-qwen4-allow-root-use-cache.patch` | The pack's `transformers 5.26.0` `config.json` carries root `use_cache`; the pinned `zig/src/families/qwen4/config.zig` allowlist predates it (`Qwen4 CUDA refused use_cache: UnsupportedQwen4`). |
| `0002-qwen4-cuda-fq4p5.patch` | The pinned engine predates `fq4p5` (CUDA code 13, 415 tensors in this pack); wires code 13 into the Qwen4 CUDA paths. |

Apply both with `patches/apply.sh` before building. Any further engine delta gets its own numbered patch file.

## Prep steps

```bash
# 1. Pin the engine
git clone -b serve/kearuga-qwen4-fitq2-dflash2 https://github.com/0xWhiteMage/TensorFold TensorFold
git -C TensorFold checkout --detach eefe98f7

# 2. Apply patches and build (detached; ~10 min CUDA codegen)
bash patches/apply.sh
cd TensorFold && zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc

# 3. Install verified tokenizer assets
#    from Qwen/Qwen4-35B-A3B/tokenizer-compat/ into both:
#    TensorFold/zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/
#    models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw/

# 4. Grammar (only if libtfgrammar.so is absent): xgrammar v0.2.8 + dlpack @ bbd2f4d3
cd TensorFold && zig build grammar -Dxgrammar=<xgrammar checkout>

# 5. Weights
hf download dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw \
  --local-dir models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2-radixark-bf16
python -m fitq.cli verify models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw

# 6. Environment and serve
cp env.example .env
# set TF_QWEN4_DFLASH_VOCAB=0 and export TENSORFOLD_API_KEY (required on 0.0.0.0)
export TENSORFOLD_API_KEY=...
./serve.sh
```

`.env` sets `PACK_DIR=models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw`, `DRAFTER_DIR=models/dflash2-radixark-bf16`, `MODE=balanced`, `HOST=0.0.0.0`, `PORT=9000`, `MODEL_NAME=tofu` (served id), `TEMPERATURE=0`, `TF_QWEN4_DFLASH_VOCAB=0`, and the Qwen4/FITQ2 knobs. The `balanced` default is `PARALLEL=4`, `CONTEXT=524288` (512K); `single` and `math` default to `PARALLEL=1`, `CONTEXT=1048576` (1M). Both fit GB10's ~109.5 GiB admission grant before activation scratch. The measured benchmarks below used `CONTEXT=131072` override.

## Validation

```bash
curl -sS -H "Authorization: Bearer $TENSORFOLD_API_KEY" http://127.0.0.1:9000/v1/models
curl -sS -H "Authorization: Bearer $TENSORFOLD_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"tofu","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}' \
  http://127.0.0.1:9000/v1/chat/completions
```

Expected: `/v1/models` reports `tofu`, and the completion returns `"ready"`. Measured cold load: 28.1 s, 131072 context, 4 lanes, DFlash2 + copy drafts, prompt cache.

## sparkDash benchmarks

Driver: sparkDash v2.95.0, greedy temperature 0, thinking off for decode/prefill, 256 new tokens, 131072 context, targeting `http://127.0.0.1:9000`. Run decode (`prose/code/structured/json` × c1/2/4/8), prefill (`4096/16384/32768/65536` × 2 passes), and quality (`qa, reason, arith, gsm8k, mmlupro`; `track` optionally excluded because ~10k tokens/item). If the GPU OOMs during quality, pause 30 minutes and resume from the checkpoint.

Record results in this README and on the remote HF model card, without local host names or paths.

## Known failure modes

| Error | Cause / fix |
|---|---|
| `Qwen4 CUDA refused use_cache: UnsupportedQwen4` | Pack's `transformers 5.26.0` config carries root `use_cache`; apply `0001`. |
| `UnsupportedFitqCode` / `Fq4p5` kernel code 13 | Pinned engine predates `fq4p5`; apply `0002`. |
| `Qwen4 CUDA refused native load: Qwen4StateRange` | Default `TF_QWEN4_DFLASH_VOCAB=98592` copies a pruned head out of `e.model.head.weight` (4 bytes for this FITQ2 pack). Set `TF_QWEN4_DFLASH_VOCAB=0`. |
| `Qwen4 CUDA refused DFlash2 config.json: UnsupportedQwen4` | Empty/missing `DRAFTER_DIR`; point it at the real DFlash2 drafter. |
| `tokenizer_config.json` digest mismatch | Engine pin vs FITQ manifest hash; copy the engine's verified `tokenizer.json` + `chat_template.jinja` into the pack dir. |
