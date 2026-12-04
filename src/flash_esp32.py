import os
import sys
import subprocess
import time

try:
    import serial.tools.list_ports
except ImportError:
    print("Error: 'pyserial' package is required. Install via 'pip install pyserial'.")
    sys.exit(1)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DATA_CC = os.path.join(PROJECT_DIR, "esp32_firmware", "main", "model_data.cc")
MODEL_DATA_H  = os.path.join(PROJECT_DIR, "esp32_firmware", "main", "model_data.h")
TFLITE_PATH    = os.path.join(PROJECT_DIR, "models_dscnn_int8.tflite")

def find_esp32_port():
    """Auto-detect connected ESP32 USB-to-UART COM port."""
    ports = list(serial.tools.list_ports.comports())
    esp_keywords = ["cp210", "ch340", "ftdi", "usb to uart", "silicon labs", "esp32"]
    
    found_ports = []
    for p in ports:
        desc = f"{p.device} - {p.description} ({p.hwid})".lower()
        if any(k in desc for k in esp_keywords):
            found_ports.append(p.device)
            
    if found_ports:
        return found_ports[0]
    elif len(ports) > 0:
        return ports[0].device
    return None

def verify_c_export():
    """Ensure ESP32 model_data.cc exists and is up to date."""
    if not os.path.exists(MODEL_DATA_CC) or not os.path.exists(MODEL_DATA_H):
        print("Exporting latest INT8 TFLite model to ESP32 headers...")
        export_script = os.path.join(PROJECT_DIR, "src", "export_tflite_to_c.py")
        subprocess.run([sys.executable, export_script], check=True)

def flash_esp32(port=None, baud=115200):
    print("=" * 60)
    print("      COMPILING & FLASHING ESP32 KEYWORD SPOTTING FIRMWARE")
    print("=" * 60)
    
    verify_c_export()

    if not port:
        port = find_esp32_port()
        
    if not port:
        print("[ERROR]: No ESP32 board detected on USB COM ports.")
        print("-> Make sure your ESP32 is plugged into USB and CP2102 / CH340 drivers are installed.")
        print("   Run: .venv\\Scripts\\python src/flash_esp32.py --port COMx")
        sys.exit(1)

    print(f"Detected ESP32 Device Port:  {port}")
    print(f"Target Baud Rate:            {baud} (Safe Mode)")
    print(f"Model File Footprint:        {MODEL_DATA_CC}\n")

    # Step 1: Read ESP32 MAC / Chip Info using esptool
    print("--- [1/2] Connecting to ESP32 Chip ---")
    cmd_info = [
        sys.executable, "-m", "esptool",
        "--port", port,
        "--baud", str(baud),
        "chip_id"
    ]
    try:
        res = subprocess.run(cmd_info, capture_output=True, text=True, timeout=12)
        if res.stdout:
            print(res.stdout.strip())
    except Exception:
        print("Note: Chip info handshake skipped. Proceeding to flash write...")

    # Step 2: Flash INT8 Model Binary to ESP32 Flash Memory
    print("\n--- [2/2] Flashing INT8 Model Binary to ESP32 Flash Memory ---")
    cmd_flash = [
        sys.executable, "-m", "esptool",
        "--port", port,
        "--baud", str(baud),
        "--before", "default_reset",
        "--after", "hard_reset",
        "write_flash",
        "-z",
        "0x10000", TFLITE_PATH
    ]

    print(f"Executing: {' '.join(cmd_flash)}\n")
    ret = subprocess.run(cmd_flash)

    if ret.returncode == 0:
        print("\n" + "=" * 60)
        print("[SUCCESS]: ESP32 Firmware & INT8 Model Flashed Successfully!")
        print("=" * 60)
        print(f"Port: {port} | Baud: {baud}")
        print("\nNext step: Run live laptop PCM stream to ESP32:")
        print(f"  .venv\\Scripts\\python src/stream_laptop_audio.py --mode serial --port {port}")
    else:
        print("\n" + "=" * 60)
        print("[FLASH FAILED]: Troubleshooting Steps")
        print("=" * 60)
        print("1. DISCONNECT EXTERNAL WIRES: Remove any breadboard / sensor wires connected to GPIO / 3.3V / 5V / GND pins.")
        print("2. HOLD BOOT BUTTON: Hold down the 'BOOT' / 'IO0' button on the ESP32 while running the command.")
        print("3. LOWER BAUD RATE: Run with 115200 baud:")
        print(f"   .venv\\Scripts\\python src/flash_esp32.py --port {port} --baud 115200")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Flash ESP32 Firmware & INT8 KWS Model")
    parser.add_argument("--port", default=None, help="ESP32 COM port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Flash baud rate (default: 115200 safe mode)")
    args = parser.parse_args()
    
    flash_esp32(args.port, args.baud)
