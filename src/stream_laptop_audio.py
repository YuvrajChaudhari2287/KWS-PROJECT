import os
import sys
import time
import argparse
import threading
import numpy as np
import soundfile as sf
import librosa
import sounddevice as sd

try:
    import psutil
except ImportError:
    psutil = None

# Non-blocking console key check for Windows
try:
    import msvcrt
except ImportError:
    msvcrt = None

# Allow imports from project root
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from config import MODEL_DSCNN_INT8, SAMPLE_RATE, WINDOW_SAMPLES
from features import extract_features

# Global streaming state
is_streaming = True
current_probability = 0.0
mcu_connected = False
mcu_port_name = "NONE"

def list_audio_devices():
    """Print all available audio input devices."""
    print("=" * 60)
    print("         AVAILABLE AUDIO INPUT DEVICES")
    print("=" * 60)
    devices = sd.query_devices()
    input_devs = []
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            input_devs.append((idx, dev))
            print(f" [{idx:2d}] {dev['name']} (Inputs: {dev['max_input_channels']}, Host API: {dev['hostapi']})")
    print("=" * 60)
    return input_devs

def create_realtime_gui(title="KWS Hardware & Stream Monitor"):
    """
    Creates a floating GUI window with real-time probability meter,
    threshold detection alert badge, MCU connection status badge, and STOP button.
    """
    global is_streaming, current_probability, mcu_connected, mcu_port_name
    try:
        import tkinter as tk
        root = tk.Tk()
        root.title(title)
        root.geometry("450x340")
        root.resizable(False, False)
        root.attributes("-topmost", True)
        root.configure(bg="#181825")

        # Header
        header_lbl = tk.Label(
            root, text="KEYWORD SPOTTING MONITOR",
            font=("Segoe UI", 12, "bold"), fg="#89b4fa", bg="#181825", pady=8
        )
        header_lbl.pack()

        # MCU Connection Badge
        mcu_status_lbl = tk.Label(
            root, text="MCU STATUS: NOT CONNECTED",
            font=("Segoe UI", 10, "bold"), fg="#f38ba8", bg="#313244",
            padx=12, pady=5, relief="flat", width=34
        )
        mcu_status_lbl.pack(pady=4)

        # Detection Status Badge
        alert_badge = tk.Label(
            root, text="[ Listening for 'NOVA'... ]",
            font=("Segoe UI", 12, "bold"), fg="#cdd6f4", bg="#313244",
            padx=15, pady=8, relief="flat", width=32
        )
        alert_badge.pack(pady=5)

        # Probability Label
        prob_lbl = tk.Label(
            root, text="Probability: 0.0%",
            font=("Segoe UI", 11, "bold"), fg="#a6e3a1", bg="#181825", pady=3
        )
        prob_lbl.pack()

        # Progress Bar Canvas
        canvas_width = 360
        canvas_height = 18
        bar_canvas = tk.Canvas(
            root, width=canvas_width, height=canvas_height,
            bg="#313244", highlightthickness=0
        )
        bar_canvas.pack(pady=4)
        rect_bar = bar_canvas.create_rectangle(0, 0, 0, canvas_height, fill="#a6e3a1", width=0)

        # Threshold Line on Progress Bar (50%)
        thresh_x = int(canvas_width * 0.5)
        bar_canvas.create_line(thresh_x, 0, thresh_x, canvas_height, fill="#f38ba8", width=2)

        # System Metrics Frame (CPU & RAM) - Shown ONLY when MCU is connected
        sys_frame = tk.Frame(root, bg="#181825", pady=6)
        
        cpu_lbl = tk.Label(
            sys_frame, text="CPU: --%",
            font=("Segoe UI", 9, "bold"), fg="#89b4fa", bg="#24273a", padx=12, pady=4, relief="flat"
        )
        cpu_lbl.grid(row=0, column=0, padx=8)

        ram_lbl = tk.Label(
            sys_frame, text="RAM: --%",
            font=("Segoe UI", 9, "bold"), fg="#cba6f7", bg="#24273a", padx=12, pady=4, relief="flat"
        )
        ram_lbl.grid(row=0, column=1, padx=8)

        frame_counter = 0

        def update_gui_loop():
            nonlocal frame_counter
            if not is_streaming:
                return
            p = current_probability
            p_pct = p * 100.0

            # Update MCU Status Banner
            if mcu_connected:
                mcu_status_lbl.config(
                    text=f"MCU HARDWARE CONNECTED ({mcu_port_name})",
                    fg="#a6e3a1", bg="#24273a"
                )
                if not sys_frame.winfo_manager():
                    sys_frame.pack(before=stop_btn)
            else:
                mcu_status_lbl.config(
                    text="MCU STATUS: NOT CONNECTED",
                    fg="#f38ba8", bg="#313244"
                )
                if sys_frame.winfo_manager():
                    sys_frame.pack_forget()

            # Update Probability Label
            prob_lbl.config(text=f"Probability: {p_pct:5.1f}%")
            
            # Update Progress Bar width
            target_w = int((p_pct / 100.0) * canvas_width)
            bar_color = "#f38ba8" if p >= 0.5 else "#a6e3a1"
            bar_canvas.coords(rect_bar, 0, 0, target_w, canvas_height)
            bar_canvas.itemconfig(rect_bar, fill=bar_color)

            # Update Alert Badge when hitting threshold (0.50)
            if p >= 0.50:
                alert_badge.config(
                    text=f"KEYWORD DETECTED: 'NOVA' ({p_pct:.1f}%)",
                    bg="#a6e3a1", fg="#11111b"
                )
            else:
                alert_badge.config(
                    text="[ Listening for 'NOVA'... ]",
                    bg="#313244", fg="#cdd6f4"
                )

            # Update CPU and RAM usage metrics ONLY if MCU connected
            frame_counter += 1
            if mcu_connected and psutil and frame_counter % 5 == 0:
                cpu_p = psutil.cpu_percent()
                ram_p = psutil.virtual_memory().percent
                cpu_lbl.config(text=f"CPU: {cpu_p:4.1f}%")
                ram_lbl.config(text=f"RAM: {ram_p:4.1f}%")

            root.after(80, update_gui_loop)

        def on_stop():
            global is_streaming
            is_streaming = False
            header_lbl.config(text="STREAM STOPPED", fg="#f38ba8")
            root.after(400, root.destroy)

        stop_btn = tk.Button(
            root, text="STOP STREAMING",
            font=("Segoe UI", 10, "bold"), bg="#f38ba8", fg="#11111b",
            activebackground="#e78284", activeforeground="#11111b",
            relief="flat", padx=22, pady=6, command=on_stop
        )
        stop_btn.pack(pady=10)

        root.protocol("WM_DELETE_WINDOW", on_stop)
        root.after(100, update_gui_loop)
        root.mainloop()
    except Exception:
        pass  # Fallback gracefully if headless environment

def check_console_stop():
    """Check if 'q' or Enter has been pressed in console."""
    global is_streaming
    if msvcrt and msvcrt.kbhit():
        ch = msvcrt.getch()
        if ch in [b'q', b'Q', b'\r', b'\n', b' ']:
            is_streaming = False
            return True
    return False

def parse_args():
    parser = argparse.ArgumentParser(description="Laptop Audio Streamer for STM32 / ESP32 Keyword Spotting")
    parser.add_argument("--mode", choices=["simulation", "mic", "serial"], default="simulation",
                        help="Mode: 'simulation' (file test), 'mic' (live laptop mic), 'serial' (UART to STM32/ESP32)")
    parser.add_argument("--port", default="COM3", help="Serial port for MCU (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--audio", default=None, help="Path to WAV audio file")
    parser.add_argument("--device", default=None, help="Audio input device index or name (e.g. --device 1 or --device 'Headset')")
    parser.add_argument("--list-devices", action="store_true", help="List all available audio input devices and exit")
    parser.add_argument("--no-gui", action="store_true", help="Disable GUI stop button window")
    return parser.parse_args()

def resolve_device(device_arg):
    if device_arg is None:
        return None
    try:
        return int(device_arg)
    except ValueError:
        devices = sd.query_devices()
        for idx, dev in enumerate(devices):
            if device_arg.lower() in dev["name"].lower() and dev["max_input_channels"] > 0:
                print(f"Selected audio input device [{idx}]: {dev['name']}")
                return idx
        print(f"Warning: Could not match device string '{device_arg}'. Using system default microphone.")
        return None

def run_simulation_stream(audio_path=None, enable_gui=True):
    import tensorflow as tf
    global is_streaming, current_probability, mcu_connected
    is_streaming = True
    mcu_connected = False
    
    print("=" * 60)
    print("      LAPTOP AUDIO STREAMING — MCU SIMULATION MODE")
    print("=" * 60)
    print(f"Loading Quantized INT8 Model: {MODEL_DSCNN_INT8}")
    
    if enable_gui:
        gui_thread = threading.Thread(target=create_realtime_gui, args=("MCU Simulation Streamer",), daemon=True)
        gui_thread.start()

    interpreter = tf.lite.Interpreter(model_path=MODEL_DSCNN_INT8)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_scale, input_zero = input_details[0]["quantization"]
    output_scale, output_zero = output_details[0]["quantization"]
    
    # Load audio clips
    if audio_path and os.path.exists(audio_path):
        audio_files = [audio_path]
    else:
        nova_dir = os.path.join(PROJECT_DIR, "dataset", "raw", "nova")
        unk_dir = os.path.join(PROJECT_DIR, "dataset", "raw", "no")
        nova_files = [os.path.join(nova_dir, f) for f in os.listdir(nova_dir)[:5]] if os.path.exists(nova_dir) else []
        unk_files = [os.path.join(unk_dir, f) for f in os.listdir(unk_dir)[:5]] if os.path.exists(unk_dir) else []
        audio_files = nova_files + unk_files
    
    print(f"Streaming {len(audio_files)} audio clips into inference engine...\n")
    
    for idx, fpath in enumerate(audio_files):
        if not is_streaming:
            break
        fname = os.path.basename(fpath)
        audio, _ = librosa.load(fpath, sr=SAMPLE_RATE, mono=True)
        if len(audio) < WINDOW_SAMPLES:
            audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
        else:
            audio = audio[:WINDOW_SAMPLES]
            
        feats = extract_features(audio)
        feats = feats[..., np.newaxis].astype(np.float32)
        
        # Quantize input to INT8
        feats_int8 = np.round(feats / input_scale + input_zero).clip(-128, 127).astype(np.int8)
        
        # Invoke TFLite
        interpreter.set_tensor(input_details[0]["index"], feats_int8[np.newaxis])
        interpreter.invoke()
        
        out_int8 = interpreter.get_tensor(output_details[0]["index"])
        logit = float(np.squeeze((out_int8.astype(np.float32) - output_zero) * output_scale))
        p_nova = float(1.0 / (1.0 + np.exp(-logit)))
        current_probability = p_nova
        
        bar_len = int(p_nova * 30)
        bar = "#" * bar_len + "-" * (30 - bar_len)
        status = ">>> [** NOVA DETECTED! **] <<<" if p_nova >= 0.5 else "[ UNKNOWN ]"
        
        print(f"[{idx+1:02d}/{len(audio_files):02d}] {fname:<15} | {bar} | Prob: {p_nova*100:6.2f}% | {status}")
        time.sleep(0.5)
        
    print("\n" + "=" * 60)
    print("Streaming Simulation Complete.")
    print("=" * 60)

def run_mic_stream(device=None, enable_gui=True):
    import tensorflow as tf
    global is_streaming, current_probability, mcu_connected
    is_streaming = True
    mcu_connected = False

    device_idx = resolve_device(device)
    dev_info = sd.query_devices(device_idx, "input") if device_idx is not None else sd.query_devices(kind="input")

    print("=" * 60)
    print("      LIVE LAPTOP MICROPHONE KEYWORD SPOTTING")
    print("=" * 60)
    print(f"Active Audio Input:  {dev_info['name']}")
    print(f"Quantized Model:     {MODEL_DSCNN_INT8}")
    print("Speak into your mic/headphones (say 'NOVA' to trigger detection)...")
    print("CONTROL: Click 'STOP STREAMING' window or press 'q'/Enter in console.")
    print("WATCHDOG: Prompts warning if no audio is streamed for 20 seconds.\n")
    
    if enable_gui:
        gui_thread = threading.Thread(target=create_realtime_gui, args=("KWS Live Mic Streamer",), daemon=True)
        gui_thread.start()

    interpreter = tf.lite.Interpreter(model_path=MODEL_DSCNN_INT8)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_scale, input_zero = input_details[0]["quantization"]
    output_scale, output_zero = output_details[0]["quantization"]
    
    buffer = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    step_samples = 4000  # 0.25 sec hop
    
    last_audio_time = time.time()
    silence_warned = False

    def callback(indata, frames, time_info, status):
        nonlocal buffer, last_audio_time, silence_warned
        audio_chunk = indata[:, 0]
        rms = float(np.sqrt(np.mean(audio_chunk**2)))
        
        # Audio activity threshold
        if rms > 0.001:
            last_audio_time = time.time()
            silence_warned = False
            
        buffer = np.roll(buffer, -len(audio_chunk))
        buffer[-len(audio_chunk):] = audio_chunk

    with sd.InputStream(device=device_idx, samplerate=SAMPLE_RATE, channels=1, blocksize=step_samples, callback=callback):
        frame_cnt = 0
        try:
            while is_streaming:
                if check_console_stop():
                    break
                time.sleep(0.25)
                frame_cnt += 1
                
                # 20-second audio silence watchdog
                idle_sec = time.time() - last_audio_time
                if idle_sec >= 20.0 and not silence_warned:
                    print(f"\n\n[WARNING]: No audio input detected for {int(idle_sec)} seconds! Please check microphone/headphone connection or speak up.")
                    silence_warned = True
                
                feats = extract_features(buffer)
                feats = feats[..., np.newaxis].astype(np.float32)
                feats_int8 = np.round(feats / input_scale + input_zero).clip(-128, 127).astype(np.int8)
                
                interpreter.set_tensor(input_details[0]["index"], feats_int8[np.newaxis])
                interpreter.invoke()
                
                out_int8 = interpreter.get_tensor(output_details[0]["index"])
                logit = float(np.squeeze((out_int8.astype(np.float32) - output_zero) * output_scale))
                p_nova = float(1.0 / (1.0 + np.exp(-logit)))
                current_probability = p_nova
                
                bar_len = int(p_nova * 30)
                bar = "#" * bar_len + "-" * (30 - bar_len)
                det_str = ">>> [** NOVA DETECTED! **] <<<" if p_nova >= 0.5 else "[ Listening... ]"
                print(f"[Frame {frame_cnt:04d}] {bar} | Prob: {p_nova*100:6.2f}% | {det_str}", end="\r")
        except KeyboardInterrupt:
            pass
        finally:
            print("\n\n" + "=" * 60)
            print("Live Microphone Streaming Stopped Successfully.")
            print("=" * 60)

def run_serial_stream(port, baud, audio_path=None, device=None, enable_gui=True):
    global is_streaming, current_probability, mcu_connected, mcu_port_name
    is_streaming = True
    mcu_connected = False
    mcu_port_name = port

    try:
        import serial
    except ImportError:
        print("Error: 'pyserial' package is required. Install via 'pip install pyserial'.")
        return

    device_idx = resolve_device(device)
    dev_info = sd.query_devices(device_idx, "input") if device_idx is not None else sd.query_devices(kind="input")
        
    print("=" * 60)
    print(f"      LIVE LAPTOP MIC STREAMING TO MCU (ESP32 / STM32)")
    print(f"      UART Port: {port} @ {baud} baud")
    print("=" * 60)
    print(f"Active Audio Input:  {dev_info['name']}")
    print(f"Streaming live laptop audio to ESP32 / STM32 hardware on port {port}...")
    print("CONTROL: Click 'STOP STREAMING' window or press 'q'/Enter in console.")
    print("WATCHDOG: Prompts warning if no audio is streamed for 20 seconds.\n")
    
    if enable_gui:
        gui_thread = threading.Thread(target=create_realtime_gui, args=("MCU Serial Streamer (ESP32/STM32)",), daemon=True)
        gui_thread.start()

    try:
        ser = serial.Serial(port, baud, timeout=1.0)
        mcu_connected = True
        print(f"Connected to ESP32 / STM32 hardware on {port} @ {baud} baud.")
    except Exception as e:
        mcu_connected = False
        print(f"Could not open serial port {port}: {e}")
        print("MCU Hardware is NOT connected. Falling back to local simulation mode...\n")
        run_simulation_stream(audio_path, enable_gui)
        return

    step_samples = 1600  # 0.1s chunk (1600 samples * 2 bytes = 3200 bytes)
    last_audio_time = time.time()
    silence_warned = False
    
    def audio_callback(indata, frames, time_info, status):
        nonlocal last_audio_time, silence_warned
        if not is_streaming:
            return
        pcm16 = (indata[:, 0] * 32767.0).clip(-32768, 32767).astype(np.int16)
        rms = float(np.sqrt(np.mean(indata[:, 0]**2)))
        if rms > 0.001:
            last_audio_time = time.time()
            silence_warned = False
        raw_bytes = pcm16.tobytes()
        try:
            ser.write(raw_bytes)
        except Exception:
            pass

    try:
        with sd.InputStream(device=device_idx, samplerate=SAMPLE_RATE, channels=1, blocksize=step_samples, callback=audio_callback):
            packet_count = 0
            while is_streaming:
                if check_console_stop():
                    break
                time.sleep(0.1)
                packet_count += 1
                
                idle_sec = time.time() - last_audio_time
                if idle_sec >= 20.0 and not silence_warned:
                    print(f"\n\n[WARNING]: No audio input detected for {int(idle_sec)} seconds! Please check microphone/headphone volume or speak up.")
                    silence_warned = True
                    
                if ser.in_waiting:
                    line = ser.readline().decode('utf-8', errors='ignore').strip()
                    if line:
                        print(f"\n[MCU Response]: {line}")
                        if "NOVA" in line.upper():
                            current_probability = 0.98
                        else:
                            current_probability = 0.05
                print(f"[Streaming to MCU] Sent packet #{packet_count:04d} ({step_samples*2} bytes)", end="\r")
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        mcu_connected = False
        print("\n\n" + "=" * 60)
        print("Serial UART Streaming Stopped Successfully.")
        print("=" * 60)

if __name__ == "__main__":
    args = parse_args()
    if args.list_devices:
        list_audio_devices()
        sys.exit(0)

    enable_gui = not args.no_gui
    if args.mode == "simulation":
        run_simulation_stream(args.audio, enable_gui)
    elif args.mode == "mic":
        run_mic_stream(args.device, enable_gui)
    else:
        run_serial_stream(args.port, args.baud, args.audio, args.device, enable_gui)
