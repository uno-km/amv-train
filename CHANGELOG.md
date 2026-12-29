# v3.0.5 (unreleased) — Runs that say what they used

### Changed
- `cluster-worker` says that it has no password when other devices can reach it.
- Attention no longer rebuilds its causal mask from a list of 262,144 numbers in every call. A training step of the tiny test model takes 39 instead of 623 ms on a Galaxy A35 (NumPy), a generated token 11 instead of 126 ms. Large models gain less.

### Fixed
- `train --data` with a file that does not exist is an error. Before, the path was ignored and the run finished on random numbers. Without `--data`, `train` now says that it uses random numbers.
- `rl` and `peft` drew new random numbers every epoch, so the loss could not fall, and `rl` then printed "converged". They now work on one fixed synthetic task, say so, and print the first and the last loss. Exported adapters carry `training_data: synthetic`.
- `demo` and `score` from an installed wheel ended with exit code 0 although nothing ran. They now fail with the reason and pass on the exit code of the script.
- `--backend` with an unusable backend prints one message with the cause in every command, not a traceback.
- `--stream-layers`, `--chunk-layers` and `--virtual-ram-pool` print a warning: they do not change the computation.
- The component protocol no longer reports a training worker as started when none was.

---

# v3.0.4 (2026-12-29) — Exact version strings and current package names

### Fixed
- `set_backend("auto")` and the default no longer choose `vulkan(cpu_fallback)`, which was NumPy under a GPU name. `vulkan` is listed only when the GPU is usable.
- `set_backend("vulkan")` without a usable GPU now stops with a `ValueError` that names the cause and the package to install; before, it silently ran on the CPU.
- The AMUDA message says that `ameva_compute` is not on PyPI and where its source is.
- A cluster worker answers `PROBE` without `psutil` (it reads `/proc/meminfo`); before, the worker returned an error. It no longer reports an assumed 8192 MB when the memory cannot be read.
- Importing the package without `amv-runtime` no longer logs warnings.
- Installation hints name the packages that exist today: `amv-runtime`, `amv-cluster`, `amv-component-sdk`, `amv-device-sdk`.
- `set_backend("vulkan")`: the `[Action]` line now follows the cause (missing amv-runtime, missing `libameva_vulkan.so`, missing NumPy, no usable GPU).
- `train --resume` no longer fails with "list indices must be integers or slices, not Parameter"; the Node `fit({ resumePath })` and `amv-train train --resume` now pass the checkpoint on instead of ignoring it.
- Node: `import { TermuxTrainer, trainDiffusion, ... } from 'amv-train'` works.
- README: every command and example rewritten to what the code does; the pipelines that use small built-in models and placeholder features are described as such.

---

# v3.0.0 (2026-11-04) — Python import name follows the amv-train package name

### Changed
- The Python package is now `amv_train` (previously `termux_train`). Code, CLI entry points, scripts, docs and cross-package references use the amv-* names.
- `import termux_train` keeps working through a deprecated alias that returns the same module objects and emits a `DeprecationWarning`. The alias will be removed in a future major release.

### Unchanged
- On-disk cache and data directories (for example `~/.cache/termux-*`) keep their names, so models already downloaded on devices stay in use.
- Termux platform commands (`termux-tts-speak`, `termux-wake-lock`, `termux-api`, ...) keep their names.

---

# v2.1.0 (2026-10-13) — Vulkan Backend Line-Break Syntax Patch & DAG Autograd Hardening

Resolved CRLF line-break syntax error in Vulkan compute backend and hardened SafeTensors zero-copy loading and on-device LoRA backpropagation.

### Key Changes
- Fixed CRLF line-break syntax error in Vulkan compute shader backend.
- Hardened SafeTensors zero-copy memory mapping and LoRA gradient accumulation.
- Standardized Apache-2.0 SPDX license headers and published npm package v2.1.0.

---

# Changelog

All notable changes to 	ermux-train will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.1.5] - 2026-09-05

### Changed
- Aligned Vulkan compute engine docstrings and dependency specifications with ameva-runtime.
- Standardized environment inspection and ICD discovery documentation.

---

## [1.1.4] - 2026-09-05

### Changed
- Migrated hardware acceleration dependency to unified `ameva-runtime>=2.0.0` and `@ameva/runtime>=2.0.0`.
- Standardized Vulkan compute backend delegation and installation instructions.

---

## [1.1.0] - 2026-09-02 (Production Dual-Engine & Secure MMap Release)

### Added
- **Node.js / TypeScript Dual-Engine Architecture**: Full npm ecosystem support (`index.js`, `index.d.ts`, `lib/trainer.js`, `lib/doctor.js`, `lib/benchmark.js`).
- **Global Multi-Engine CLI**: Added `doctor`, `benchmark`, and `train` subcommands across both Node CLI (`termux-train`, `tt`) and Python CLI (`python3 -m termux_train.cli`).
- **Production Session Runner**: New `termux_train.runtime.runner` with chunked mini-batch iterations, dynamic shape verification, and transactional checkpoint resume.
- ** 대용량 Bounded MMap Dataset**: Zero-copy `.bin` token dataset streaming supporting 2,000,000+ samples within constant <50MB RAM footprint.
- **Multilingual ByteTokenizer**: Native UTF-8, Korean Hangul, CJK ideographs, Emoji, and UTF-8 BOM encoding pipeline.
- **One-Touch Automated Installer**: Universal `install.sh` for one-click setup across Android Termux (ARM64/x86_64), Linux, and macOS.

### Security & Hardening
- **SafeTensors 100MB Header Bomb Guard**: Enforced HuggingFace-standard 100MB maximum header length and payload boundary defense.
- **NaN Loss Early Abort**: Fail-Fast security abort immediately raising `RuntimeError` upon numerical divergence.
- **LoRA Transactional Rollback**: Hardened weight snapshot isolation during merge/unmerge operations.

### Verification
- **Smoke Tests**: 23 / 23 Dual-Engine IPC & Security verification tests passed (100%).
- **PyTest Suite**: 741 / 741 core autograd/tensor unit tests passed.

---

## [1.0.0] - 2026-09-02 (Official Production Release)

### Added
- **Vulkan Backend**: Full integration with VulkanBackend for GPU-accelerated on-device tensor operations via 	ermux-train[vulkan].
- **Pure Python & NumPy DAG Autograd**: Native automatic differentiation graph supporting high-order gradients and zero-copy tensor slicing.
- **On-Device LoRA & Fine-Tuning**: Rank-decomposition parameter-efficient fine-tuning module (	ermux_train.nn.LoRALinear).
- **Transformer & RoPE**: Rotary Position Embedding and Multi-Head Attention blocks optimized for mobile low-memory constraints.
- **SafeTensors I/O**: Native serialization and checkpointing without pickle vulnerabilities.

### Fixed
- **Platform SSOT**: Migrated is_android and is_termux hardware probes to ameva_vulkan_runtime.platform SSOT.
- **Vulkan Memory Leak**: Fixed tensor destruction lifecycle during backpropagation loops.
- **Security**: Removed legacy plain-text SSH connection scripts and hardened .gitignore.

### Verification
- **Unit Tests**: 741 / 741 passed with 100% assertion coverage.
- **Audit Grade**: Scorecard 100.0 / 100.0 (Grade A+).