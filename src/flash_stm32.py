import os
import sys
import glob
import subprocess
import argparse

# Paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIRMWARE_DIR = os.path.join(PROJECT_DIR, "stm32_firmware")
BUILD_DIR = os.path.join(FIRMWARE_DIR, "build")

# Executables
GCC = r"C:\Program Files\Arm\GNU Toolchain mingw-w64-x86_64-arm-none-eabi\bin\arm-none-eabi-gcc.exe"
GXX = r"C:\Program Files\Arm\GNU Toolchain mingw-w64-x86_64-arm-none-eabi\bin\arm-none-eabi-g++.exe"
OBJCOPY = r"C:\Program Files\Arm\GNU Toolchain mingw-w64-x86_64-arm-none-eabi\bin\arm-none-eabi-objcopy.exe"

# Search for STM32_Programmer_CLI.exe
PROGRAMMER_CLI = None
st_search = glob.glob(r"C:\ST\STM32CubeIDE_2.2.0\**\STM32_Programmer_CLI.exe", recursive=True)
if st_search:
    PROGRAMMER_CLI = st_search[0]

def build_firmware():
    print("=" * 60)
    print("      COMPILING STM32 FIRMWARE WITH ARM-NONE-EABI-GCC")
    print("=" * 60)
    
    os.makedirs(BUILD_DIR, exist_ok=True)
    
    src_files = [
        os.path.join(FIRMWARE_DIR, "Core", "Src", "main.c"),
        os.path.join(FIRMWARE_DIR, "Core", "Src", "model_data.cc"),
        os.path.join(FIRMWARE_DIR, "Core", "Src", "startup_stm32f4.s")
    ]
    
    inc_dir = os.path.join(FIRMWARE_DIR, "Core", "Inc")
    linker_script = os.path.join(FIRMWARE_DIR, "STM32F4_FLASH.ld")
    elf_out = os.path.join(BUILD_DIR, "firmware.elf")
    bin_out = os.path.join(BUILD_DIR, "firmware.bin")
    
    cmd = [
        GXX,
        "-mcpu=cortex-m4",
        "-mthumb",
        "-O2",
        "-ffunction-sections",
        "-fdata-sections",
        f"-I{inc_dir}",
        f"-T{linker_script}",
        "-Wl,--gc-sections",
        "-Wl,-Map=" + os.path.join(BUILD_DIR, "firmware.map"),
        "-specs=nosys.specs"
    ] + src_files + ["-o", elf_out]
    
    print("Executing compile command...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Compilation Failed:\n{res.stderr}")
        return False
        
    print(f"SUCCESS: Compiled ELF binary -> {elf_out}")
    
    # Convert to BIN
    objcopy_cmd = [OBJCOPY, "-O", "binary", elf_out, bin_out]
    res_bin = subprocess.run(objcopy_cmd, capture_output=True, text=True)
    if res_bin.returncode != 0:
        print(f"Objcopy Failed:\n{res_bin.stderr}")
        return False
        
    bin_size = os.path.getsize(bin_out)
    print(f"SUCCESS: Generated FLASH Binary -> {bin_out} ({bin_size / 1024:.2f} KB)")
    return True

def flash_microcontroller():
    if not PROGRAMMER_CLI or not os.path.exists(PROGRAMMER_CLI):
        print("Error: STM32_Programmer_CLI.exe not found.")
        return False
        
    bin_out = os.path.join(BUILD_DIR, "firmware.bin")
    if not os.path.exists(bin_out):
        print("Error: Binary file does not exist. Run build first.")
        return False
        
    print("=" * 60)
    print("      FLASHING FIRMWARE TO STM32 OVER ST-LINK (SWD)")
    print("=" * 60)
    
    cmd = [
        PROGRAMMER_CLI,
        "-c", "port=SWD",
        "-w", bin_out, "0x08000000",
        "-v",
        "-rst"
    ]
    
    print(f"Running STM32_Programmer_CLI: {cmd}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        if "No debug probe detected" in res.stdout or "No debug probe detected" in res.stderr:
            print("\n" + "=" * 60)
            print(" DIAGNOSTIC TIP FOR USB TYPE-C CABLE CONNECTION:")
            print("=" * 60)
            print("1. DATA CABLE: Ensure your Type-C USB cable supports DATA transfer")
            print("   (many phone cables are charge-only and lack USB data lines).")
            print("2. RE-PLUG / RESET: Unplug and re-plug the Type-C cable, or press")
            print("   the RST / NRST button on your STM32 board.")
            print("3. ST-LINK / DFU PORT: If using a BlackPill / custom board via Type-C,")
            print("   hold BOOT0 button while plugging in to enter DFU mode.")
            print("=" * 60)
        return False
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and Flash STM32 Keyword Spotting Firmware")
    parser.add_argument("--build-only", action="store_true", help="Compile firmware without flashing")
    args = parser.parse_args()
    
    if build_firmware():
        if not args.build_only:
            flash_microcontroller()
