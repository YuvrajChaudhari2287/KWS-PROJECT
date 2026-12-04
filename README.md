# Keyword Spotting (KWS) Project — `"nova"` Wake-Word Engine

End-to-end **Keyword Spotting (KWS)** pipeline for detecting the wake word **`"nova"`** in real time, designed for resource-constrained microcontrollers (**STM32F4 Cortex-M4** and **ESP32 / ESP32-S3**) using a **Depthwise-Separable CNN (DS-CNN-S)** quantized to **full INT8 TensorFlow Lite** (`46.22 KB`).

This README is structured to give both human collaborators and AI assistants full context on the architecture, every file in the repository, how to run the project, and what is intentionally excluded from Git.

---

## 1. Architecture & Signal Processing Pipeline

| Stage | Configuration / Details |
| :--- | :--- |
| **Target Keyword** | `"nova"` (binary classification: `0 = unknown`, `1 = nova`) |
| **Audio Format** | `16,000 Hz` mono, 1-second sliding window (`16,000` samples), `0.25 s` hop (`4,000` samples) |
| **Feature Extraction** | 128-band **Log-Mel Spectrogram** (`N_FFT = 1024`, `HOP_LENGTH = 80`, `N_FRAMES = 201`), normalized to `[0.0, 1.0]` |
| **Model Input Shape** | `(128, 201, 1)` |
| **Model Architecture** | **DS-CNN-S** (Entry `Conv2D` + 4× Depthwise-Separable Conv blocks + Global Average Pooling + `Dense`), inspired by Zhang et al., *"Hello Edge: Keyword Spotting on Microcontrollers"* (`arXiv:1711.07128`) |
| **Quantization** | Full **INT8** Post-Training Quantization (`models_dscnn_int8.tflite`, `47,112` bytes / `46.22 KB`) |
| **MCU Deployment** | Exported as C++ `alignas(16) const unsigned char g_model[]` (`model_data.cc` / `model_data.h`) for STM32 and ESP32 |

> **Important Note on History / Consistency:**  
> Earlier baseline experiments (`baseline0`–`baseline3`) used MFCCs or the `"yes"` keyword from Google Speech Commands. The current production pipeline standardizes **all** training, quantization, evaluation, and live streaming on **128-band Log-Mel Spectrograms** via [`features.py`](features.py) and shared constants in [`config.py`](config.py). Always import from `config.py` and `features.py` instead of duplicating hyperparameters.

---

## 2. Repository Structure & File Reference

### Root Files
| File | Purpose |
| :--- | :--- |
| `RESEARCH_ROADMAP.md` | **Status audit & remaining tasks** for achieving research novelty (unseen-speaker/SNR tests, streaming DET/FA-per-hour, Log-Mel ablation, on-device TFLite Micro firmware, and cross-MCU profiling). |
| `config.py` | **Single source of truth** for audio, Log-Mel, label, dataset path, training, streaming, and quantization hyperparameters. Run `python config.py` to self-test. |
| `features.py` | **Shared feature extractor** (`load_audio`, `extract_features`, `extract_features_from_file`) producing `(128, 201)` float32 Log-Mel spectrograms. Run `python features.py` to self-test. |
| `requirements.txt` | Core Python dependencies (`tensorflow`, `numpy`, `librosa`, `scikit-learn`, `soundfile`, `matplotlib`). Optional runtime extras: `sounddevice`, `pyserial`, `av`, `psutil`. |
| `run_web_dashboard.bat` | Windows launcher that runs `.venv\Scripts\python.exe src/web_dashboard.py`. |
| `models_dscnn.keras` | Trained FP32 DS-CNN-S Keras model (`~414 KB`). |
| `models_dscnn_int8.tflite` | Full INT8 quantized TFLite model (`~47 KB`) used by dashboards, benchmarks, and C++ MCU export. |
| `models_baseline0.keras`, `models_baseline1_logmel.keras`, `models_baseline2_hardneg.keras`, `models_baseline3.keras` | Earlier baseline Keras models retained for comparison (`~100 KB` each). |
| `compare_fp32_int8.py` | Side-by-side comparison of FP32 Keras vs. INT8 TFLite predictions on sample audio files. |
| `threshold_sweep.py` | Evaluates detection rate and false activations across thresholds `[0.5, 0.6, 0.7, 0.8, 0.9]` on the FP32 DS-CNN model. |
| `stream_benchmark_int8.py` | Simulated continuous streaming benchmark using the INT8 TFLite model (`0.25 s` hop, cooldown, latency/false-activation metrics). |
| `mine_false_activations.py` | Scores negative speech commands through the INT8 model to find the highest-probability false positives. |
| `measure_memory.py` | Estimates MCU SRAM memory budget (audio ring buffer, feature tensor, pre-roll buffer). |
| `measure_bandwidth.py` | Estimates UART/wireless bandwidth savings from wake-word event-driven streaming vs. continuous PCM streaming. |
| `plot_audio_features.py` | Generates waveform, Log-Mel spectrogram, and MFCC plots into `plots/`. |

---

### `src/` — Pipeline, Dashboards & Firmware Tooling

#### Data Preparation & Feature Extraction
| Script | Purpose |
| :--- | :--- |
| `src/download_data.py` | Downloads the Google Speech Commands dataset into `dataset/raw/`. |
| `src/generate_nova_dataset.py` | Generates 1,000 augmented 1-second 16 kHz `"nova"` WAV samples from `base_nova_*.wav` recordings + background noise. |
| `src/process_whatsapp_audio.py` | Decodes WhatsApp voice/video containers (`.aac`, `.mp4`, `.opus`, `.ogg`, `.m4a`) via `av` and augments them into `"nova"` training samples. |
| `src/prepare_dataset.py` | Builds balanced train/validation/test splits for baseline0. |
| `src/prepare_hard_negative_dataset.py` | Builds dataset splits incorporating mined hard-negative samples (`baseline2`). |
| `src/prepare_baseline3.py` | Prepares `dataset/baseline3/` splits (`unknown` vs. `nova`). |
| `src/make_features.py` | Extracts MFCC features for baseline0. |
| `src/make_logmel_features.py` | Extracts Log-Mel features for baseline1. |
| `src/make_baseline2_features.py` | Extracts features for baseline2. |
| `src/make_baseline3_features.py` | Extracts `(128, 201)` Log-Mel `.npy` arrays into `dataset/features_baseline3/` for DS-CNN training & quantization. |
| `src/mine_hard_negatives.py` / `src/mine_true_hard_negatives.py` | Mines confusing non-keyword utterances from negative classes to reduce false activations. |

#### Training, Quantization & Evaluation
| Script | Purpose |
| :--- | :--- |
| `src/train_model.py` | Trains baseline0 CNN. |
| `src/train_logmel.py` | Trains baseline1 Log-Mel CNN. |
| `src/train_baseline2.py` | Trains baseline2 hard-negative CNN. |
| `src/train_baseline3.py` | Trains baseline3 CNN. |
| `src/train_dscnn.py` | **Main training script** for DS-CNN-S (`models_dscnn.keras`) using `BatchNormalization`, `ReduceLROnPlateau`, and `EarlyStopping`. |
| `src/quantize_dscnn.py` | **Main quantization script**: converts `models_dscnn.keras` → `models_dscnn_int8.tflite` using 500 representative calibration samples and full INT8 I/O. |
| `src/evaluate_model.py`, `src/evaluate_baseline3.py`, `src/evaluate_dscnn.py` | Evaluates FP32 Keras models on validation/test sets. |
| `src/evaluate_dscnn_int8.py` | Evaluates the INT8 TFLite model accuracy and confusion metrics. |
| `src/threshold_baseline3.py` | Threshold sweep helper for baseline3. |
| `src/generate_results_analysis.py` | Generates multi-stage analysis plots in `results/plots/` (raw audio/FFT, Log-Mel, DS-CNN feature maps, training curves, confusion matrix, streaming timeline). |

#### Live Streaming & Interactive Dashboards
| Script | Purpose |
| :--- | :--- |
| `src/web_dashboard.py` | **Interactive HTTP Web Dashboard** powered by `models_dscnn_int8.tflite`: live microphone streaming, real-time Log-Mel inference, STM32/ESP32 COM port scanning, MCU RAM/Flash telemetry, and TTS/STT hooks. |
| `src/mcu_kws_dashboard.py` | **Tkinter Desktop Dashboard**: live MCU serial port detection, RAM/Flash gauges, sliding ring-buffer memory inspector, and live probability meter. |
| `src/stream_laptop_audio.py` | Real-time laptop microphone streamer with floating Tkinter probability meter and optional MCU UART bridge. |
| `src/stream_dscnn.py`, `src/stream_test.py`, `src/stream_benchmark.py` | Streaming inference tests and benchmarks on FP32/TFLite models. |
| `src/audio_test.py`, `src/temporal_test.py` | Quick audio loading and temporal alignment sanity checks. |

#### Embedded Export & Flashing
| Script | Purpose |
| :--- | :--- |
| `src/export_tflite_to_c.py` | Converts `models_dscnn_int8.tflite` into C++ `model_data.cc` / `model_data.h` in both `stm32_firmware/Core/` and `esp32_firmware/main/`. |
| `src/flash_esp32.py` | Auto-detects ESP32 USB-UART port, verifies `model_data.cc`, and flashes via `esptool` / `idf.py` / PlatformIO. |
| `src/flash_stm32.py` | Compiles `stm32_firmware` with `arm-none-eabi-gcc` and flashes via `STM32_Programmer_CLI.exe`. |

---

### Firmware & Results Directories
- **`esp32_firmware/`**: ESP-IDF / PlatformIO firmware (`CMakeLists.txt`, `platformio.ini`, `main/main.cpp`, `main/model_data.cc`, `main/model_data.h`) that initializes UART0 @ `115200` baud, maintains a 1-second `16,000`-sample sliding PCM ring buffer (`4,000`-sample step), computes RMS energy, and embeds the `46.22 KB` INT8 model.
- **`stm32_firmware/`**: Bare-metal STM32F4 Cortex-M4 firmware (`STM32F4_FLASH.ld`, `.project`, `firmware.launch`, `Core/Inc/stm32f4xx.h`, `Core/Inc/model_data.h`, `Core/Src/main.c`, `Core/Src/model_data.cc`, `Core/Src/startup_stm32f4.s`, plus legacy `src/`). Initializes `PC13` LED and `USART2` @ `115200` baud (`PA2`/`PA3`) with the embedded INT8 model.
- **`results/`**: Contains [`results/RESULTS_SUMMARY.md`](results/RESULTS_SUMMARY.md) and 6 stage plots (`results/plots/stage1_*.png` – `stage6_*.png`).
- **`plots/`**: Sample audio feature visualizations (`speech_waveform.png`, `log_mel_spectrogram.png`, `mfcc.png`).

---

## 3. Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional for live mic, hardware serial scanning, and WhatsApp audio decoding:
pip install sounddevice pyserial psutil av
```

### 2. Run the Interactive Web Dashboard (Pre-trained INT8 Model Included)
Because `models_dscnn_int8.tflite` is included in the repository, you can run the live KWS dashboard immediately without retraining:
```bash
python src/web_dashboard.py
```
*(Or double-click `run_web_dashboard.bat` on Windows.)*

### 3. Retrain & Quantize from Scratch (Optional)
The curated `"nova"` + `"unknown"` audio splits (`dataset/baseline3/`), custom WhatsApp recordings (`dataset/raw_whatsapp_processed/`), and `dataset/hard_negatives/` are included in this repository, so you can extract features and retrain directly:
```bash
python src/make_baseline3_features.py
python src/train_dscnn.py
python src/quantize_dscnn.py
python src/evaluate_dscnn_int8.py
python src/export_tflite_to_c.py
```
*(To rebuild `dataset/baseline3/` from scratch, first run `python src/download_data.py`, `python src/generate_nova_dataset.py` or `python src/process_whatsapp_audio.py`, and `python src/prepare_baseline3.py`.)*

---

## 4. What Is Included vs. Excluded in Git (`.gitignore`)
- **Included:** All code, pre-trained models (`models_*.keras`, `models_dscnn_int8.tflite`), `dataset/baseline3/` (2,200 curated train/val/test WAVs), `dataset/raw_whatsapp_processed/`, `dataset/hard_negatives/`, `stm32_firmware/build/` (`firmware.bin`, `firmware.elf`, `firmware.map`), `plots/`, and `results/`.
- **Excluded:**
  - `.venv/`, `__pycache__/`: Local Python virtual environment and bytecode caches.
  - `dataset/raw/` (`~3.2 GB` Google Speech Commands) & `dataset/features_baseline3/` (`X_train.npy` is `176.66 MB`, over GitHub's `100 MB` file limit — regenerate via `python src/make_baseline3_features.py`).
  - `tflite-micro/`: Nested upstream TensorFlow Lite for Microcontrollers git repository.
