# Reference contract: TensorFold initialization and serving

Evidence is limited to the reference recipe at commit `3655556272fd97a3fb643004f177ffd24b92d216`, especially `docs/recipes/tensorfold.md` and `scripts/serve_tensorfold.sh`. No TensorFold source inspection or local GPU run was performed for this extraction.

Reference URLs:

- https://github.com/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2
- https://github.com/0xWhiteMage/TensorFold/tree/serve/kearuga-qwen4-fitq2-dflash2

## 1. Engine and build initialization

| Item | Reference fact |
|---|---|
| Engine repository | `0xWhiteMage/TensorFold` |
| Branch | `serve/kearuga-qwen4-fitq2-dflash2` |
| Resolved commit | `eefe98f7aa34e66b59a74a07c96f5d5ffd205800` |
| Toolchain | Zig 0.17.0, CUDA 13 |
| Build | `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc` |
| Binary | `zig-out/native/bin/tensorfold-native` |
| Hardware | One DGX Spark GB10, `sm_121` |

The reference describes the branch as an all-in-one serving branch combining its Qwen4 FITQ2 work, tested upstream `1272373b1b`, and `patches/wave3-dflash2-cublaslt-pruned.patch`. It lists DFlash2, SIMD FITQ2 decode/FWHT, PLE population, and related PRs as merged features. These are reference claims, not independently verified here.

Do not pass `-Dflashnext-qwen4-moe`. The reference says FITQ2 uses `families/qwen4` and the `-Dgpu` product set refuses that flag.

### Tokenizer assets

The reference says the build omits `share/tensorfold/tokenizers/qwen4-ultra/tokenizer.json` and `chat_template.jinja`. Copy both from `Qwen/Qwen4-35B-A3B` (`tokenizer-compat/`, dereferenced) and verify these SHA-256 values:

```text
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  tokenizer.json
33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  chat_template.jinja
```

The installation root relative to the native binary was verified on the target GB10 build: `zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/`.

## 2. FITQ2 detection and inputs

There is no separate FITQ2 selection flag in the reference. TensorFold detects FITQ2 from:

- `fitq_manifest.json`
- `config.json` with `quantization_config.quant_method == "fitq"`

The reference pack is `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`. It recommends local NVMe/overlay storage rather than FUSE and gives `python -m fitq.cli verify <pack>` as the integrity check.

The reference serving path uses a DFlash2 drafter through `--drafter`. Its quick start names `RadixArk/Qwen4-35B-A3B-DFlash2`; one command in `docs/recipes/tensorfold.md` names `RadixArk/Qwen4-35B-A3B-Dflash2`. This capitalization discrepancy is unresolved and must be checked before downloading. The staged launcher therefore requires a local directory and does not encode a download URL.

## 3. Serve initialization

The reference launcher constructs the equivalent of:

```bash
tensorfold-native serve "$PACK_DIR" \
  --name "$NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --parallel "$PARALLEL" \
  --context "$CONTEXT" \
  --embedding-residency "$EMBED_RESIDENCY" \
  --temperature 0 \
  --drafter "$DRAFTER_DIR"
```

The reference defaults were localhost, port `8899`, model id `kearuga-fitq2`, context `8192`, and mode `balanced`. The staged template intentionally uses `0.0.0.0`, port `9000`, and served id `tofu` for gateway integration. It also makes `TEMPERATURE` configurable while retaining the reference default of `0`.

### Reference environment knobs

| Variable | Reference/template default | Purpose stated by reference |
|---|---|---|
| `TF_QWEN4_PLE_POPULATE` | `1` | Populate the exact-BF16 PLE table when room permits |
| `TF_QWEN4_AGG_PREFILL` | `1` | Aggregated prefill path |
| `TF_QWEN4_DFLASH_CUBLAS` | `1` | Patched cuBLASLt BF16 draft projections |
| `TF_QWEN4_DFLASH_VOCAB` | `98592`; `65536` for `math` | Pruned draft-head vocabulary |
| `TF_QWEN4_DFLASH_PRICES_MS` | `20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69` | Patched round-cost pricing |

The template unsets `TF_QWEN4_FUSED_ARGMAX`, `TF_QWEN4_DFLASH_SHARED_2`, and `TF_QWEN4_LAZY_MAPS`. The reference reports the first as slower, the second as refused for lack of a shared-round cost table, and the third as refused for FITQ2.

These variables are Qwen4-specific. They are not a generic FITQ2 interface.

### Template mode defaults

| Mode | Parallel | Context | Draft vocab | Embedding residency |
|---|---:|---:|---:|---|
| `balanced` | 4 | 524288 | 98592 | auto |
| `single` | 1 | 1048576 | 98592 | auto |
| `math` | 1 | 1048576 | 65536 | auto |
| `batch` | 16 | 8192 | 98592 | auto |
| `low-vram` | 4 | 65536 | 98592 | host |

All values can be overridden with environment variables. The template makes the mode defaults explicit and requires a drafter; it does not carry over the reference's `plain` fallback or its benchmark claims. The `balanced` default is 524288 (512K) tokens for 4 streams: Qwen4 uses 23,680 B/token/stream of KV+index state, so 4 streams at 512K need ~49.7 GiB of KV on top of 43.6 GiB of weights and ~0.74 GiB for the drafter (~94 GiB before activation scratch, inside GB10's ~109.5 GiB admission grant). Single-stream modes (`single`, `math`) default to the model's full 1,048,576-token window (~23.1 GiB KV + 43.6 GiB weights + ~0.74 GiB drafter ≈ 67.5 GiB before scratch, inside the ~109.5 GiB grant), while 4 streams cannot reach 1M on 123 GiB unified.

## 4. Intentional template differences

- New standalone directory and git repository; no reference repository wholesale copy.
- Reference fork commit pinned instead of an unverified upstream substitution.
- Gateway endpoint defaults (`0.0.0.0:9000`, served id `tofu`).
- Required local pack and drafter inputs with fail-fast checks.
- Paths in `env.example` resolve relative to the recipe root.
- Build, tokenizer installation, and weight download are documented but not automated or executed.
- TandemEngine, REXL3, conversion, evaluation, and benchmark material are excluded.

## 5. Open acceptance gates

1. Confirm the exact drafter Hugging Face repository capitalization.
2. Confirm the tokenizer installation root and asset hashes on the actual build.
3. Build the pinned engine only in an approved window.
4. Verify the FITQ2 pack and drafter locally.
5. Start TensorFold and confirm `/v1/models` reports `tofu`.
6. Run a real completion and compare drafted versus `draft: false` output if exactness is required.
7. Only then create and validate a gateway model profile; no profile is staged here.
8. Optional for structured output / required tool calls: build `libtfgrammar.so` from pinned `xgrammar` `v0.2.8` (`97787376faee5ed8466cfad57c99855e4ce2f6aa`) and `dlpack` `bbd2f4d32427e548797929af08cfe2a9cbb3cf12`. Verified on the target GB10 build; without it, `tool_choice: "required"` returns HTTP 400.
9. Non-loopback binds require `TENSORFOLD_API_KEY`; loopback keyless serving was verified.
