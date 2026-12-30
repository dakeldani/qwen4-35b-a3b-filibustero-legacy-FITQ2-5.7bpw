# Changelog

## v1.0.0 — 2026-12-30

Initial release of the FITQ2-5.7bpw serving recipe for `dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw` (COBOL documentation SFT on Qwen4-35B-A3B).

- Pinned `0xWhiteMage/TensorFold` CUDA engine (`eefe98f7`) with two patches in `patches/`: root `use_cache` allowlist and FITQ2 `fq4p5` CUDA kernel (code 13).
- DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`), verified Qwen4-ultra tokenizer assets, `libtfgrammar.so`, and `fitq verify` validation (32,468 tensors, 193,463,152 scales, 5.70 bpw).
- Default context: `balanced` = 4 streams / 512K; `single` and `math` = 1 stream / 1M.
- `README.md` with setup, memory sizing, sparkDash decode/prefill/quality results, and attributions; `AGENTS.md` runbook for AI agents.
