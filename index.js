/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * amv-train: Native On-Device Deep Learning & LoRA Training Framework
 * Dual-Engine (Python & Node.js/TypeScript) Native Module for Android Termux & ARM64.
 * Open-Source under Apache License 2.0.
 */

'use strict';

const errors = require('./lib/errors');
const doctor = require('./lib/doctor');
const benchmark = require('./lib/benchmark');
const trainer = require('./lib/trainer');
const multimodal = require('./lib/multimodal');
const packageJson = require('./package.json');

const version = packageJson.version;

// One assignment per name: Node finds the names for ESM `import { ... }` by reading these lines.
exports.version = version;
exports.__version__ = version;
exports.errors = errors;
exports.doctor = doctor.runDoctor;
exports.runDoctor = doctor.runDoctor;
exports.invalidatePythonCache = doctor.invalidatePythonCache;
exports.benchmark = benchmark.runBenchmarkAsync;
exports.runBenchmark = benchmark.runBenchmark;
exports.runBenchmarkAsync = benchmark.runBenchmarkAsync;
exports.TermuxTrainer = trainer.TermuxTrainer;
exports.Trainer = trainer.TermuxTrainer;
exports.trainDiffusion = multimodal.trainDiffusion;
exports.trainVision = multimodal.trainVision;
exports.trainSTT = multimodal.trainSTT;
exports.trainTTS = multimodal.trainTTS;
exports.runClusterProbe = multimodal.runClusterProbe;
