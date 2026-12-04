import os
import sys

# Paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TFLITE_PATH = os.path.join(PROJECT_DIR, "models_dscnn_int8.tflite")

# Targets: STM32 and ESP32
TARGET_PATHS = [
    (
        os.path.join(PROJECT_DIR, "stm32_firmware", "Core", "Src", "model_data.cc"),
        os.path.join(PROJECT_DIR, "stm32_firmware", "Core", "Inc", "model_data.h")
    ),
    (
        os.path.join(PROJECT_DIR, "esp32_firmware", "main", "model_data.cc"),
        os.path.join(PROJECT_DIR, "esp32_firmware", "main", "model_data.h")
    )
]

if not os.path.exists(TFLITE_PATH):
    print(f"Error: {TFLITE_PATH} does not exist.")
    sys.exit(1)

with open(TFLITE_PATH, "rb") as f:
    model_bytes = f.read()

model_len = len(model_bytes)

print("=" * 60)
print("      EXPORTING INT8 MODEL TO STM32 & ESP32 C++ HEADERS")
print("=" * 60)

for cpp_path, h_path in TARGET_PATHS:
    os.makedirs(os.path.dirname(h_path), exist_ok=True)
    os.makedirs(os.path.dirname(cpp_path), exist_ok=True)
    
    # Write model_data.h
    with open(h_path, "w") as f:
        f.write("#ifndef MODEL_DATA_H_\n")
        f.write("#define MODEL_DATA_H_\n\n")
        f.write("#include <cstddef>\n\n")
        f.write("extern const unsigned char g_model[];\n")
        f.write(f"extern const size_t g_model_len;\n\n")
        f.write("#endif  // MODEL_DATA_H_\n")

    # Write model_data.cc
    with open(cpp_path, "w") as f:
        f.write('#include "model_data.h"\n\n')
        f.write(f"const size_t g_model_len = {model_len};\n\n")
        f.write("alignas(16) const unsigned char g_model[] = {\n  ")
        
        hex_bytes = [f"0x{b:02x}" for b in model_bytes]
        lines = []
        for i in range(0, len(hex_bytes), 12):
            lines.append(", ".join(hex_bytes[i:i+12]))
        
        f.write(",\n  ".join(lines))
        f.write("\n};\n")

    target_name = "STM32" if "stm32" in cpp_path else "ESP32"
    print(f"[{target_name}] Header:  {h_path}")
    print(f"[{target_name}] Source:  {cpp_path}")

print("\n" + "=" * 60)
print(f"Exported model size: {model_len / 1024:.2f} KB ({model_len} bytes)")
print("Export Complete for STM32 & ESP32.")
print("=" * 60)
