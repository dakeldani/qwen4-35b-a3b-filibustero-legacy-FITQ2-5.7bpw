# Agent runbook — fitq2-qwen4-tensorfold

This directory is a **staged recipe**, not a tofu lane. Anything an agent does here must leave `~/.tofu` and live lanes alone unless dani explicitly names a serve window. There is no `.git` in this directory; `patches/` is the record of engine deltas.

## Hard rules

1. **Every engine change is a `.patch` file.** Never leave direct edits in `TensorFold/`. Add `patches/000N-*.patch`, add its `git -C TensorFold apply` line to `patches/apply.sh`, then `patches/apply.sh` and rebuild. `git -C TensorFold status --porcelain` must show only the applied patch changes (19 modified files for patch 0001 + 0002).
2. **No lane config.** Do not run `add-tofu-llm` or write `.tofu/models/*.yaml` unless dani says so.
3. **No dry run.** `serve.sh` has no `--dry-run`; it validates env and inputs, then `exec`s `tensorfold-native`. `./serve.sh` is the preflight *and* the server. Passing preflight means it is serving on `0.0.0.0:9000`.
4. **Detached long jobs.** Engine builds take ~10 minutes on bab; start with `setsid nohup ... > /tmp/fitq2-engine-<n>.log 2>&1; echo $? > /tmp/fitq2-engine-<n>.rc` so the ssh call returns and the process survives. Poll the `.rc` file; `pgrep -f` matches its own command line.
5. **API key on non-loopback bind.** `HOST=0.0.0.0` needs `TENSORFOLD_API_KEY` exported before `./serve.sh`. On bab the staged key is in `/tmp/fitq2-api-key`; pass it with `export TENSORFOLD_API_KEY="$(cat /tmp/fitq2-api-key)"`. Do not write it into `.env` or logs.
6. **Serve window discipline.** Before starting a server, check `ps -eo pid,args | grep tensorfold-native` and `ss -lntu | grep :9000`; kill the old PID explicitly (`pkill -f` over ssh can kill the ssh caller).
7. **Patch file changes, config changes, and deploys are separate steps.** Report first, apply after dani says so. Writing anything published under dani's name (HF cards, posts, READMEs published in his name) runs the `humanizer` skill with `/Users/dakeldani/dani-architect/templates/personal-style/email.md` first.

## Inputs (verified, on bab)

- Recipe: `dakeldani/fitq2-qwen4-tensorfold` @ `9c9c533`, `.git` removed; `serve.sh` sha256 `d6afb2096f0d486bdfda2ce5a9cdd2279be5d126c7adef0c678724bb3094b917`.
- Engine: `0xWhiteMage/TensorFold` @ `eefe98f7` (branch `serve/kearuga-qwen4-fitq2-dflash2`), detached, with `patches/0001` + `0002` applied.
- Default weight: https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw → `models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw` (44G, 5.70 bpw, 32,468 tensors, 193,463,152 scales, `fitq verify` PASS).
- Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` → `models/dflash2-radixark-bf16` (0.74G).
- Tokenizer: `Qwen/Qwen4-35B-A3B/tokenizer-compat/{tokenizer.json,chat_template.jinja}`, SHA-256 verified against the engine's `MANIFEST.sha256`; copied to `TensorFold/zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/` and to `models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw/`.
- Zig 0.17.0 at `~/.local/opt/zig-aarch64-linux-0.17.0` (`~/.local/bin/zig`); `fitq` in `~/.venvs/fitq` + `~/src/fitq`.

## Prepare from scratch

```bash
cd ~/.runners && git clone https://github.com/dakeldani/fitq2-qwen4-tensorfold filibustero-cyber-red-fitq2
cd filibustero-cyber-red-fitq2 && git checkout --detach 9c9c533 && rm -rf .git
git clone -b serve/kearuga-qwen4-fitq2-dflash2 https://github.com/0xWhiteMage/TensorFold TensorFold
git -C TensorFold checkout --detach eefe98f7
./patches/apply.sh
cd TensorFold && PATH=$HOME/.local/bin:$PATH zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
```

If `.git` in `TensorFold/` is missing, re-clone at `eefe98f7` before `apply.sh` — the patches only apply to that clean base.

Tokenizer assets (the engine verifies their SHA-256 against its Qwen4-ultra bundle; `use_hf_tokenizer` skips `tokenizer_config.json` digest check):

```bash
BASE=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat
DST=$HOME/.runners/filibustero-cyber-red-fitq2/TensorFold/zig-out/native/share/tensorfold/tokenizers/qwen4-ultra
mkdir -p "$DST"
curl -L "$BASE/tokenizer.json" -o "$DST/tokenizer.json"
curl -L "$BASE/chat_template.jinja" -o "$DST/chat_template.jinja"
sha256sum "$DST/tokenizer.json" "$DST/chat_template.jinja"   # compare with MANIFEST.sha256
cp "$DST/tokenizer.json" "$DST/chat_template.jinja" "$HOME/.runners/filibustero-cyber-red-fitq2/models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw/"
```

Grammar (only needed if you removed `libtfgrammar.so`): xgrammar v0.2.8 + dlpack @ `bbd2f4d3` in `/tmp/fitq2-xgrammar`, then `zig build grammar -Dxgrammar=/tmp/fitq2-xgrammar` in `TensorFold/`.

Weights (the default weight is https://huggingface.co/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw):

```bash
hf download dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw --local-dir models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2-radixark-bf16
```

Then:

```bash
~/.venvs/fitq/bin/python -m fitq.cli verify models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw
```

`fitq verify` must print PASS (32,468 tensors, 193,463,152 scales, 5.70 bpw) before anything is served.

## Environment and serving

`.env` sets `PACK_DIR=models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw`, `DRAFTER_DIR=models/dflash2-radixark-bf16`, `MODE=balanced`, `HOST=0.0.0.0`, `PORT=9000`, `MODEL_NAME=tofu`, `TEMPERATURE=0`, and the Qwen4/FITQ2 knobs:

```
TF_QWEN4_PLE_POPULATE=1
TF_QWEN4_AGG_PREFILL=1
TF_QWEN4_DFLASH_CUBLAS=1
TF_QWEN4_DFLASH_VOCAB=0
```

**`TF_QWEN4_DFLASH_VOCAB=0` is required for this FITQ2 pack.** The balanced-mode default (`98592`) makes the DFlash2 loader copy a pruned head out of the BF16 `e.model.head.weight`, which is 4 bytes for this pack and aborts startup with `Qwen4StateRange`.

Start (detached, key in env, 65536 context):

```bash
cd ~/.runners/filibustero-cyber-red-fitq2
export TENSORFOLD_API_KEY="$(cat /tmp/fitq2-api-key)"
set -a; . ./.env; set +a
export TENSORFOLD_API_KEY CONTEXT=65536
setsid nohup env TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" CONTEXT=65536 HOST=0.0.0.0 PORT=9000 ./serve.sh \
  > /tmp/fitq2-serve-final.log 2>&1 </dev/null &
```

Verify readiness (~32s load):

```bash
KEY=$(cat /tmp/fitq2-api-key)
curl -sS -H "Authorization: Bearer $KEY" http://127.0.0.1:9000/v1/models
curl -sS -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"tofu","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}' \
  http://127.0.0.1:9000/v1/chat/completions
```

## sparkDash benchmarks (from tofu)

The driver `/tmp/fitq2-sparkdash-bench.mjs` on tofu (sparkDash v2.95.0, `/home/dakeldani/sparkdash`, Node `/opt/node24/bin/node`) runs decode `prose/code/structured/json` × c1/2/4/8, prefill `4096/16384/32768/65536` × 2 passes, and quality 1238 items. Dependencies are installed (`npm install --omit=dev`).

```bash
KEY=$(ssh bab 'cat /tmp/fitq2-api-key')
ssh tofu "setsid nohup env API_KEY='$KEY' /opt/node24/bin/node /tmp/fitq2-sparkdash-bench.mjs /tmp/fitq2-sparkdash > /tmp/fitq2-sparkdash.log 2>&1 < /dev/null &"
```

Note: 64K prefill needs the server started with `--context 131072` (the 65536-token window leaves no room for the padded prompt). Quality takes ~20+ min; watch `quality-active.json` `progress.done/1238`.

## Failure table

| Symptom | Cause / fix |
|---|---|
| `Qwen4 CUDA refused use_cache: UnsupportedQwen4` | `config.zig` root-key allowlist lacks `use_cache` → apply `0001`. |
| `UnsupportedFitqCode` / `Fq4p5` code 13 | Engine predates `fq4p5` → apply `0002`. |
| `Qwen4 CUDA refused native load: Qwen4StateRange` | `TF_QWEN4_DFLASH_VOCAB` not 0 → set it to 0 in `.env`. |
| `Qwen4 CUDA refused DFlash2 config.json: UnsupportedQwen4` | `DRAFTER_DIR` is empty or wrong → point at `models/dflash2-radixark-bf16`. |
| `Non-loopback HOST requires TENSORFOLD_API_KEY` | Export the key before `./serve.sh`. |
| `HTTP 400 ... maximum context length is 65536` | 64K prefill prompt padding exceeds 65536 → restart with `CONTEXT=131072`. |
| `zig build` cache stale after switching patches | Run `./patches/apply.sh` first; it resets `TensorFold/` to clean `eefe98f7` before applying both patches. |

Lesson 115 in `filibustero/docs/fili-lessons.md` records the patch-file rule.
