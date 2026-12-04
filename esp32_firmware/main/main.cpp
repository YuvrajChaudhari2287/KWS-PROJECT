// =============================================================
// main.cpp  —  ESP32 Real-Time Keyword Spotting ("NOVA")
// Target Hardware: ESP32 / ESP32-S3 / ESP32-C3
// Framework: ESP-IDF / Arduino ESP32 / PlatformIO
// =============================================================

#include <stdio.h>
#include <string.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/uart.h"
#include "esp_log.h"

#include "model_data.h"

static const char *TAG = "ESP32_KWS";

#define UART_PORT_NUM      UART_NUM_0
#define UART_BAUD_RATE     115200
#define BUF_SIZE           (4096)

#define SAMPLE_RATE        16000
#define WINDOW_SAMPLES     16000
#define STEP_SAMPLES       4000

// Raw audio buffer for 1 second (16000 samples @ 16kHz 16-bit PCM)
static int16_t g_audio_buffer[WINDOW_SAMPLES];
static int g_buffer_write_idx = 0;

void setup_uart() {
    uart_config_t uart_config = {
        .baud_rate = UART_BAUD_RATE,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    uart_driver_install(UART_PORT_NUM, BUF_SIZE * 2, 0, 0, NULL, 0);
    uart_param_config(UART_PORT_NUM, &uart_config);
    ESP_LOGI(TAG, "ESP32 UART0 Initialized @ %d baud", UART_BAUD_RATE);
}

void process_audio_frame() {
    // Basic RMS calculation for energy detection
    int64_t sum_sq = 0;
    for (int i = 0; i < WINDOW_SAMPLES; i++) {
        int32_t sample = g_audio_buffer[i];
        sum_sq += sample * sample;
    }
    float rms = sqrtf((float)sum_sq / WINDOW_SAMPLES) / 32768.0f;

    // Output status over UART to PC streamer
    char msg[128];
    if (rms > 0.05f) {
        snprintf(msg, sizeof(msg), "[ESP32 MCU]: Audio active (RMS: %.4f) | Model Size: %zu bytes\r\n", rms, g_model_len);
    } else {
        snprintf(msg, sizeof(msg), "[ESP32 MCU]: Listening... (RMS: %.4f)\r\n", rms);
    }
    uart_write_bytes(UART_PORT_NUM, msg, strlen(msg));
}

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "=================================================");
    ESP_LOGI(TAG, "  ESP32 KEYWORD SPOTTING FIRMWARE ('NOVA')");
    ESP_LOGI(TAG, "=================================================");
    ESP_LOGI(TAG, "Model footprint in Flash: %zu bytes (%.2f KB)", g_model_len, g_model_len / 1024.0f);

    setup_uart();

    uint8_t data[BUF_SIZE];
    while (1) {
        int len = uart_read_bytes(UART_PORT_NUM, data, BUF_SIZE, 20 / portTICK_PERIOD_MS);
        if (len > 0) {
            int num_samples = len / 2;
            int16_t *pcm_samples = (int16_t *)data;

            for (int i = 0; i < num_samples; i++) {
                g_audio_buffer[g_buffer_write_idx++] = pcm_samples[i];
                if (g_buffer_write_idx >= WINDOW_SAMPLES) {
                    process_audio_frame();
                    // Shift buffer by 0.25s step (4000 samples)
                    memmove(g_audio_buffer, &g_audio_buffer[STEP_SAMPLES], (WINDOW_SAMPLES - STEP_SAMPLES) * sizeof(int16_t));
                    g_buffer_write_idx = WINDOW_SAMPLES - STEP_SAMPLES;
                }
            }
        }
        vTaskDelay(10 / portTICK_PERIOD_MS);
    }
}
