# Keyword Spotting (KWS) — Multi-Stage Processing & Results Summary

This document presents the visual results, spectrograms, feature activations, model training curves, and quantization metrics for the **"nova"** keyword spotting model designed for STM32 microcontrollers.

---

## Stage 1: Raw 16kHz Audio Waveform & FFT Spectrum

The input audio is captured or streamed at 16,000 Hz mono PCM format (1 second window = 16,000 samples).

![Stage 1: Raw Audio Waveform & FFT Spectrum](file:///c:/Users/ssc23/KWS_Project/results/plots/stage1_raw_audio.png)

- **Upper Plot**: Time-domain amplitude waveform of the spoken keyword *"nova"*.
- **Lower Plot**: Fast Fourier Transform (FFT) Power Spectrum showing acoustic resonance energy peaks between 200 Hz and 4,000 Hz.

---

## Stage 2: 128-Band Log-Mel Spectrogram Extraction

Raw audio is transformed into a 2D Log-Mel Spectrogram (`128 Mel Filterbanks × 201 Time Frames`).

![Stage 2: 128-Band Log-Mel Spectrogram](file:///c:/Users/ssc23/KWS_Project/results/plots/stage2_logmel_spectrogram.png)

- **Input Dimension**: `(128, 201, 1)` fed to the Convolutional Neural Network.
- **Normalization**: Scaled to range `[0.0, 1.0]` dB scale, preventing noise amplification.

---

## Stage 3: Deep Layer Feature Activations (DS-CNN-S)

Visualizing the spatial feature maps extracted by successive Depthwise-Separable Convolutional layers.

![Stage 3: DS-CNN Feature Maps](file:///c:/Users/ssc23/KWS_Project/results/plots/stage3_feature_maps.png)

- Early layers detect low-level spectral formants.
- Deeper Depthwise-Separable blocks extract complex temporal acoustic patterns of the keyword *"nova"*.

---

## Stage 4: Model Training & Validation Convergence

Accuracy and Loss progress over 10 training epochs.

![Stage 4: Training & Validation Curves](file:///c:/Users/ssc23/KWS_Project/results/plots/stage4_training_curves.png)

- **Training Accuracy**: 99.7%
- **Validation Accuracy**: 99.3%

---

## Stage 5: FP32 Keras vs INT8 TFLite Quantization

Comparison between full precision FP32 model and INT8 Post-Training Quantized TFLite model.

![Stage 5: FP32 vs INT8 Confusion Matrix](file:///c:/Users/ssc23/KWS_Project/results/plots/stage5_confusion_matrix.png)

| Metric | FP32 Keras Model | INT8 TFLite Model |
| :--- | :--- | :--- |
| **Model Size** | 267.7 KB | **46.22 KB** (82.7% reduction) |
| **Accuracy** | 100.0% | **99.5%** |
| **Target Hardware** | Laptop / Server | **STM32 Cortex-M MCU** |

---

## Stage 6: Real-Time Audio Streaming Keyword Detection

Simulated real-time audio stream containing intermittent utterances of *"nova"*.

![Stage 6: Real-Time Streaming Detection Timeline](file:///c:/Users/ssc23/KWS_Project/results/plots/stage6_streaming_timeline.png)

- **Detection Threshold**: Probability `P >= 0.50` triggers *"NOVA DETECTED!"* LED notification.
