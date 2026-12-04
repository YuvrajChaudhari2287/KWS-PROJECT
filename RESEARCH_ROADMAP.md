# Research & Product Roadmap — Achieving Novelty in TinyML KWS (`"nova"`)

> **Purpose of this file (for AI Assistants & Collaborators):**  
> This document tracks what is **already implemented**, what **still needs to be verified**, and the **exact remaining tasks** required to turn this repository into a publishable TinyML research paper (and/or standalone hardware product).

---

## 1. Current Status Audit

### Already Implemented in the Codebase
- **Shared Feature & Config Pipeline (`config.py`, `features.py`)**: Standardized `16 kHz` mono audio, `1 s` window (`16,000` samples), `0.25 s` streaming hop (`4,000` samples), `128`-band Log-Mel Spectrogram (`N_FFT=1024`, `HOP_LENGTH=80`, `N_FRAMES=201`) normalized to `[0.0, 1.0]`.
- **Few-Shot Custom Keyword Bootstrapping (`src/process_whatsapp_audio.py`, `src/generate_nova_dataset.py`)**: Generates `1,000` augmented `"nova"` clips from `8` base WhatsApp voice recordings (`dataset/raw_whatsapp_processed/`) using pitch/speed resampling and background noise mixing.
- **Hard-Negative Mining (`src/mine_hard_negatives.py`, `src/mine_true_hard_negatives.py`, `mine_false_activations.py`)**: Mines confusing non-keyword words to suppress false activations across baseline iterations (`baseline0` → `baseline3` → `DS-CNN-S`).
- **DS-CNN-S Training & Full INT8 Quantization (`src/train_dscnn.py`, `src/quantize_dscnn.py`)**: Produces `models_dscnn.keras` (`~414 KB`) and `models_dscnn_int8.tflite` (`47,112 bytes` / `46.22 KB`). `results/RESULTS_SUMMARY.md` records `99.7%` train / `99.3%` val accuracy and `99.5%` INT8 accuracy *(re-run `src/evaluate_dscnn_int8.py` after cloning/regenerating `dataset/features_baseline3/` to independently verify on your machine)*.
- **Dual-MCU C-Array Export & Live PC Dashboards (`src/export_tflite_to_c.py`, `src/web_dashboard.py`, `src/mcu_kws_dashboard.py`)**: Exports `model_data.cc` / `model_data.h` to `esp32_firmware/main/` and `stm32_firmware/Core/`, and runs live INT8 inference from a PC microphone.

### Gaps / Not Yet Done (Required for Research Novelty & Hardware Verification)
1. **On-Device MCU Inference & Log-Mel Front-End (`esp32_firmware/`, `stm32_firmware/`)**:
   - `esp32_firmware/main/main.cpp` currently reads UART PCM and computes RMS energy only.
   - `stm32_firmware/Core/Src/main.c` currently initializes GPIO/USART2 and blinks the `PC13` LED only.
   - Neither firmware currently runs on-chip `128 × 201` Log-Mel extraction or the `tflite-micro` interpreter.
2. **Unseen-Speaker & Real-Noise Generalization**:
   - No held-out evaluation split with **unseen speakers** (speakers absent from the 8 base `"nova"` recordings) or controlled SNR sweeps (`0 dB`, `5 dB`, `10 dB`, `20 dB`).
3. **Continuous Streaming FA/hr & DET Curves**:
   - `stream_benchmark_int8.py` and `threshold_sweep.py` test short concatenated clips, not multi-hour continuous speech/noise streams needed to report **False Activations per Hour (FA/hr)** vs. **False Rejection Rate (FRR)**.
4. **Front-End Resolution vs. MCU Cost Ablation**:
   - No systematic study of `(N_MELS, N_FFT, HOP_LENGTH, N_FRAMES)` (e.g., `40 × 49` vs. `64 × 101` vs. `128 × 201`) against INT8 accuracy, on-chip FFT latency, and peak SRAM.
5. **Measured On-Hardware Profiling**:
   - No measured latency (ms), peak SRAM (Tensor Arena + FFT + ring buffer), Flash, or energy (mJ/inference) from physical STM32F4, ESP32, or ESP32-S3 boards.

---

## 2. Remaining Tasks to Achieve Research Novelty

### Task 1 — Unseen-Speaker & Noisy SNR Evaluation Suite
- **Goal:** Prove the few-shot + hard-negative pipeline generalizes beyond the 8 base recordings.
- **Actions for AI/Developer:**
  1. Collect a held-out test set of `"nova"` utterances from **new, unseen speakers** (never used in `dataset/raw_whatsapp_processed/` or `dataset/baseline3/train/`).
  2. Create `src/evaluate_snr_and_speakers.py` that mixes unseen `"nova"` clips and negative speech with background noise at `SNR ∈ {0, 5, 10, 20, clean} dB` and evaluates `models_baseline0.keras` through `models_dscnn_int8.tflite`.
  3. Run `src/evaluate_dscnn_int8.py` and log reproducible confusion matrices and F1/FAR/FRR numbers.

### Task 2 — Continuous Streaming Benchmark (FA/hr vs. FRR / DET Curve)
- **Goal:** Replace isolated clip accuracy with industry-standard streaming KWS metrics.
- **Actions for AI/Developer:**
  1. Extend `stream_benchmark_int8.py` (or add `src/benchmark_streaming_det.py`) to stream ≥ 1–2 hours of continuous non-keyword speech/noise (e.g., concatenated Speech Commands + noise/podcasts) with periodic `"nova"` insertions.
  2. Sweep detection thresholds `P ∈ [0.1, 0.99]` and output a **DET curve (False Rejection Rate vs. False Activations per Hour)** and **detection latency (ms)**.
  3. Run an ablation comparing training **with** vs. **without** hard-negative mining (`mine_hard_negatives.py`) on FA/hr.

### Task 3 — Front-End Feature Resolution vs. MCU Cost Ablation (Core Research Contribution)
- **Goal:** Quantify whether high-resolution `128 × 201` Log-Mel helps few-shot `"nova"` enough to justify its MCU FFT/SRAM cost compared to `40 × 49` or `64 × 101`.
- **Actions for AI/Developer:**
  1. Parameterize `N_MELS`, `N_FFT`, `HOP_LENGTH`, and `N_FRAMES` cleanly via CLI/experiment configs without breaking `config.py` defaults.
  2. Train and INT8-quantize DS-CNN-S models for `(40, 49)`, `(64, 101)`, and `(128, 201)`.
  3. Compare **INT8 accuracy, FA/hr, TFLite model size, MACs/FLOPs, and feature-extraction RAM/cycles**.

### Task 4 — Complete On-Device TFLite Micro + Log-Mel Firmware (ESP32 / ESP32-S3 & STM32F4)
- **Goal:** Move from PC-side inference to genuine standalone microcontroller execution.
- **Actions for AI/Developer:**
  1. **ESP32 / ESP32-S3 (`esp32_firmware/`)**:
     - Integrate `tflite-micro` (esp-tflite-micro) into `esp32_firmware/main/CMakeLists.txt`.
     - Add on-chip fixed-point/float FFT + Mel filterbank + log-compression matching `features.py` (or `esp-dsp` FFT) and verify numerical parity against `features.py`.
     - Add an I2S microphone driver (e.g., INMP441 @ `16 kHz`) feeding the `16,000`-sample ring buffer, and run `MicroInterpreter` on `g_model[]` (`model_data.cc`).
  2. **STM32F4 (`stm32_firmware/`)**:
     - Integrate `tflite-micro` + CMSIS-DSP (`arm_rfft_fast_f32` / `q15`) for on-chip Log-Mel extraction and `MicroInterpreter` inference, toggling `PC13` LED and logging detections over `USART2`.

### Task 5 — Cross-MCU Hardware Benchmarking & Paper Packaging
- **Goal:** Generate publication-ready tables and figures across **2–3 contrasting MCU architectures** (e.g., **STM32F4 Cortex-M4**, **ESP32 LX6**, **ESP32-S3 LX7 Vector**).
- **Actions for AI/Developer:**
  1. Measure and record **Feature Extraction Time (ms)**, **CNN Inference Time (ms)**, **Total Latency (ms)**, **Peak SRAM (KB)**, **Flash (KB)**, and **Power / Energy per Inference (mW / mJ)** on real hardware.
  2. Add a script (`src/generate_paper_figures.py`) to plot the **Accuracy vs. Latency vs. Energy Pareto curves** and **DET curves (FA/hr vs. FRR)** for the manuscript.
