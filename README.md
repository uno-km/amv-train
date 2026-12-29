# AMV-Train

> **마이그레이션 안내**: 이 패키지는 `termux-train`에서 `amv-train`로 이름이 바뀌었습니다. 기존 `termux-train` 배포본(PyPI/npm)은 호환을 위해 당분간 유지되나 deprecated 상태이며 더 이상 갱신되지 않습니다. `pip install amv-train` / `npm install amv-train`로 전환하십시오.
>
> Android **Termux 환경** 또는 **안드로이드 Linux 커널(루팅 없이 Linux 환경이 구동되는 모든 디바이스)** 에서 동작합니다 — Termux 전용이 아닙니다.

[![PyPI](https://img.shields.io/pypi/v/amv-train.svg?style=flat-square&color=0369a1)](https://pypi.org/project/amv-train/)
[![Python](https://img.shields.io/pypi/pyversions/amv-train.svg?style=flat-square)](https://pypi.org/project/amv-train/)
[![npm](https://img.shields.io/npm/v/amv-train.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-train)
[![npm downloads](https://img.shields.io/npm/dm/amv-train.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-train)
[![License](https://img.shields.io/badge/License-Apache_2.0-004499.svg?style=flat-square)](https://github.com/uno-km/amv-train)

> On-device training of small models and LoRA / DoRA adapters in Python (with an optional NumPy backend), with a command line, a Python API and a Node.js wrapper. Runs on Android Termux and other Linux systems.

## Installation

```bash
pkg install python python-numpy   # Termux; NumPy is optional (without it training runs in pure Python)
pip install amv-train
```

## Quick start

```bash
amv-train doctor
amv-train train --model lora --epochs 3 --checkpoint lora.safetensors
amv-train train --model lora --epochs 3 --resume lora.safetensors
```

`train` without `--data` uses random synthetic data, which checks that training runs and teaches the model nothing. It prints one line per epoch and ends with `__DONE__`:

```
__METRICS__:{"event": "step", "epoch": 1, "totalEpochs": 3, "loss": 1.31, "step": 4, "totalSteps": 12, "batchesPerEpoch": 4, "latencyMs": 5.5}
__METRICS__:{"event": "checkpoint", "path": "lora.safetensors", "tensorsSaved": 6, "sizeBytes": 6771}
__DONE__
```

Training on your own data:

- `.jsonl` / `.json`: one object per line, `{"input": [numbers], "target": [numbers]}` (`--model mlp` or `lora`)
- `.safetensors`: tensors `inputs` and `targets` (`--model mlp` or `lora`)
- `.txt`: plain text, read as bytes (`--model transformer`); `.bin` / `.mmap`: token file

```bash
amv-train train --model transformer --data corpus.txt --epochs 2 --seq-len 16 --batch-size 4 --checkpoint tiny.safetensors
```

`--model` builds one of three small models created from scratch: an MLP, a LoRA linear layer, or a two-layer transformer. `train` does not load an existing language model.

## Python

```python
import amv_train as tt
from amv_train import nn, optim

x = tt.randn((16, 32))
y = tt.randn((16, 32))

model = nn.LoRALinear(in_features=32, out_features=32, rank=4)
optimizer = optim.AdamW(nn.adapter_parameters(model), lr=0.01)
criterion = nn.MSELoss()

for step in range(5):
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    print(step, loss.item())

tt.adapters.export_target_adapter(model, target="llamacpp", output_path="adapter.safetensors")
```

## Node.js

The npm package is a wrapper: training runs in the Python package, so `pip install amv-train` is needed as well.

```bash
npm install amv-train
```

```javascript
const { TermuxTrainer } = require('amv-train');   // `import { TermuxTrainer } from 'amv-train'` also works

async function main() {
  const trainer = new TermuxTrainer({ modelType: 'lora', dim: 32, loraRank: 4 });
  trainer.on('step', (m) => console.log(m.epoch, m.loss));
  const result = await trainer.fit({ epochs: 3, checkpointPath: 'lora.safetensors' });
  console.log(result.status, result.checkpoint.path);
}

main();
```

`fit()` takes `epochs`, `lr`, `dataPath`, `checkpointPath`, `resumePath` and resolves to `{ status, epochs, modelType, checkpoint }`. The other exports are `runDoctor()`, `runBenchmark()`, `benchmark()` (async), and `trainDiffusion()`, `trainVision()`, `trainSTT()`, `trainTTS()`, `runClusterProbe()`, which run the CLI command of the same name (option names in camelCase, for example `imageDir`) and resolve to `{ status, subcommand, stdout, stderr }`.

`npm install -g amv-train` installs a Node `amv-train` command with the same name as the Python one. Its `train` passes on only `--model`, `--dim`, `--rank`, `--epochs`, `--lr`, `--batch-size`, `--seq-len`, `--backend`, `--data`, `--checkpoint` and `--resume`, and `benchmark` only `--dim` and `--json`; most other commands are handed to the Python CLI.

## Image, speech and vision pipelines, PEFT and RL

```bash
amv-train diffusion-train --image-dir ./images --resolution 256 --epochs 1 --output diffusion.safetensors
amv-train vision-train --data ./vlm.jsonl --epochs 1 --output vision.safetensors
amv-train stt-train --data ./speech.jsonl --epochs 1 --output stt.safetensors
amv-train tts-train --data ./voice.jsonl --epochs 1 --output tts.safetensors
amv-train peft --type lora --epochs 3 --output adapter.safetensors
amv-train export --adapter adapter.safetensors --target bitnet --output exported.safetensors
amv-train rl --method dpo --epochs 3
```

Python: `tt.diffusion.train_diffusion_lora`, `tt.vision.train_vision_vlm_lora`, `tt.audio.train_stt_lora`, `tt.audio.train_tts_lora`.

What these do today, so that the results are not mistaken for more:

- They train small, randomly initialised models that are part of this package. No Stable Diffusion, Whisper, TTS, vision-language or BitNet model is loaded, and the written adapters do not correspond to any of those models.
- `diffusion-train` uses downscaled pixels as latents (no VAE). `vision-train`, `stt-train` and `tts-train` derive image and audio features from a hash of the first 4096 bytes of each file, not from its content.
- `peft` and `rl` run on one fixed synthetic task made of random numbers. They print the first and the last loss; an exported adapter carries `training_data: synthetic`.
- Adapters are SafeTensors files with a `_config.json` next to them. They are not GGUF files.

Dataset lines: vision `{"image": "a.png", "question": "...", "answer": "..."}`, speech and voice `{"audio": "a.wav", "text": "..."}`. A directory of files (with `.txt` next to them) also works.

## Backends

`--backend` / `set_backend()`: `auto`, `numpy`, `python`, `vulkan`, `amuda`. `auto` takes the first usable of `amuda`, `vulkan`, `numpy`, `python`; a backend that is not usable is rejected with its cause.

- `vulkan` offloads matrix multiplication only, and needs `amv-runtime`, NumPy, a usable GPU and the library `libameva_vulkan.so`. That library is not in the `amv-runtime` 2.9.0 wheel, `ameva install` does not provide it and there is no published download, so with published packages alone `vulkan` is not available.
- `amuda` needs the module `ameva_compute`, which is not on PyPI ([source](https://github.com/uno-km/ameva-compute)).

## Multiple devices

```bash
amv-train cluster-worker --port 50052
amv-train cluster-probe --rpc 192.168.0.11:50052,192.168.0.12:50052
```

`cluster-worker` starts a worker that reports its memory; `cluster-probe` lists the workers and adds up their memory. The protocol has no authentication: use it on a network you trust. `train --rpc` only checks that the addresses accept a connection; the training itself runs on the local device.

## Options

| Command | Options [default] |
| :--- | :--- |
| `info` | `--json` |
| `doctor` | `--json` |
| `benchmark` | `--dim` [256], `--json` |
| `check` | - |
| `score` | - |
| `demo` | `demo_number` |
| `train` | `--model` (mlp/lora/transformer) [mlp], `--data`, `--dim` [32], `--rank` [8], `--epochs` [5], `--lr` [0.001], `--batch-size` [16], `--seq-len` [32], `--backend` [auto], `--checkpoint`, `--resume`, `--rpc`, `-ts`, `--tensor-split`, `--cluster-rpc-servers`, `--cluster-split-mode`, `--cluster-tensor-split`, `--cluster-vram-budget`, `--vocab-slice`, `--chunk-layers`, `--stream-layers`, `--virtual-ram-pool` |
| `cluster-worker` | `--host` [0.0.0.0], `--port` [50052], `--backend` [auto], `--guard-band` [300] |
| `cluster-probe` | `--rpc` **required**, `--guard-band` [300] |
| `peft` | `--type` (lora/dora) [lora], `--target` (llamacpp/bitnet/diffusion/vision/tts/stt) [llamacpp], `--dim` [64], `--rank` [8], `--alpha` [16.0], `--epochs` [5], `--lr` [0.001], `--batch-size` [16], `--backend` [auto], `--output` |
| `diffusion-train` | `--image-dir` **required**, `--output`, `--prompt` [a photo of subject], `--resolution` (256/512/768) [512], `--epochs` [5], `--lr` [0.001], `--batch-size` [1], `--rank` [4], `--alpha` [1.0], `--backend` [auto] |
| `vision-train` | `--data` **required**, `--output`, `--epochs` [5], `--lr` [0.001], `--batch-size` [1], `--rank` [4], `--alpha` [1.0], `--backend` [auto] |
| `stt-train` | `--data` **required**, `--output`, `--epochs` [5], `--lr` [0.001], `--batch-size` [1], `--rank` [4], `--alpha` [1.0], `--backend` [auto] |
| `tts-train` | `--data` **required**, `--output`, `--epochs` [5], `--lr` [0.001], `--batch-size` [1], `--rank` [4], `--alpha` [1.0], `--backend` [auto] |
| `rl` | `--method` (grpo/dpo/ppo) [grpo], `--group-size` [4], `--epochs` [5], `--lr` [0.001], `--beta` [0.04], `--epsilon` [0.2], `--backend` [auto] |
| `export` | `--adapter` **required**, `--target` (llamacpp/bitnet/diffusion/vision/tts/stt) **required**, `--output` **required**, `--base-model` [unknown] |
| `component`, `model`, `instance` | control commands from `amv-component-sdk`; see `amv-train component --help` |

`amv-train --version` prints the version. Notes:

- `--stream-layers`, `--chunk-layers` and `--virtual-ram-pool` are accepted but do not change how the computation runs; `train` prints a warning when they are given. `--vocab-slice N` limits the transformer output to the first N token ids.
- `train` without `--data` uses random numbers and says so. A dataset path that does not exist is an error (up to 3.0.4 it was ignored and random numbers were used).
- `demo` and `score` need a source checkout (the example and test files are not in the wheel).

---

## Official Documentation & Foundation Resources

- [Official Architecture & API Reference](https://ameva.pro/lib/train/)
- [Ecosystem Metrics & Registry Stats](https://ameva.pro/foundation/metrics)
- [AMEVA Open-Source Foundation Portal](https://ameva.pro/foundation/index.html)

---

## Open-Source Attribution & License

Licensed under the **Apache-2.0 License**. Copyright (c) 2026 Eunho Kim ([@uno-km](https://github.com/uno-km)) and the AMEVA Open-Source Foundation.
