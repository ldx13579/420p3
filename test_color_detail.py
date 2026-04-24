import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from config import Config
from utils import text_to_binary, binary_to_text, extract_from_module_grid, remove_quiet_zone

test_data = 'Hello 3D Barcode!'

print("=" * 60)
print("Test: Color Barcode Full Pipeline (Fixed)")
print("=" * 60)

generator = Planar3DBarcode()
recognizer = PlanarRecognizer()

print(f"\nOriginal data: '{test_data}'")

color_barcode = generator.encode_color_3d(test_data)
print(f"\nGenerated barcode shape: {color_barcode.shape}")

quiet_zone = generator.quiet_zone * generator.module_size
barcode_no_quiet = remove_quiet_zone(color_barcode, quiet_zone)
hsv = cv2.cvtColor(barcode_no_quiet, cv2.COLOR_RGB2HSV)

module_size = generator.module_size

h_grid = extract_from_module_grid(hsv[..., 0], module_size)
s_grid = extract_from_module_grid(hsv[..., 1], module_size)
v_grid = extract_from_module_grid(hsv[..., 2], module_size)

combined_grid = np.stack([h_grid, s_grid, v_grid], axis=-1)

print("\n" + "=" * 60)
print("Step 1: Check format info positions")
print("=" * 60)

print(f"Position (3,0): H={int(h_grid[3,0])}, S={int(s_grid[3,0])}, V={int(v_grid[3,0])}")
print(f"Position (3,1): H={int(h_grid[3,1])}, S={int(s_grid[3,1])}, V={int(v_grid[3,1])}")
print(f"Position (0,3): H={int(h_grid[0,3])}, S={int(s_grid[0,3])}, V={int(v_grid[0,3])}")
print(f"Position (1,3): H={int(h_grid[1,3])}, S={int(s_grid[1,3])}, V={int(v_grid[1,3])}")

print("\n" + "=" * 60)
print("Step 2: Decode format info manually")
print("=" * 60)

format_h1 = int(h_grid[3, 0])
format_h2 = int(h_grid[0, 3])

print(f"format_h1 = {format_h1}")
print(f"format_h2 = {format_h2}")

format_value = format_h1 if format_h1 == format_h2 else format_h1
print(f"format_value = {format_value}")

h_idx = (format_value >> 4) & 0x3
s_idx = (format_value >> 2) & 0x3
v_idx = format_value & 0x3

print(f"\nh_idx = (37 >> 4) & 0x3 = ({format_value >> 4}) & 0x3 = {h_idx}")
print(f"s_idx = (37 >> 2) & 0x3 = ({format_value >> 2}) & 0x3 = {s_idx}")
print(f"v_idx = 37 & 0x3 = {format_value} & 0x3 = {v_idx}")

hue_bins = 2 ** (h_idx + 1)
sat_bins = 2 ** (s_idx + 1)
val_bins = 2 ** (v_idx + 1)

print(f"\nhue_bins = 2^({h_idx}+1) = {hue_bins}")
print(f"sat_bins = 2^({s_idx}+1) = {sat_bins}")
print(f"val_bins = 2^({v_idx}+1) = {val_bins}")

print(f"\nExpected: hue_bins=8, sat_bins=4, val_bins=4")

print("\n" + "=" * 60)
print("Step 3: Check first 5 data modules")
print("=" * 60)

data_positions = [
    (0, 4), (1, 4), (2, 3), (2, 4), (3, 2)
]

hue_bins_actual = 8
sat_bins_actual = 4
val_bins_actual = 4

hue_bits = int(np.log2(hue_bins_actual))
sat_bits = int(np.log2(sat_bins_actual))
val_bits = int(np.log2(val_bins_actual))

print(f"hue_bits={hue_bits}, sat_bits={sat_bits}, val_bits={val_bits}")

for idx, (i, j) in enumerate(data_positions):
    h = int(h_grid[i, j])
    s = int(s_grid[i, j])
    v = int(v_grid[i, j])
    
    h_level = int((h / 179.0) * (hue_bins_actual - 1) + 0.5)
    s_clamped = max(64, s)
    s_level = int(((s_clamped - 64) / 191.0) * (sat_bins_actual - 1) + 0.5)
    v_clamped = max(64, v)
    v_level = int(((v_clamped - 64) / 191.0) * (val_bins_actual - 1) + 0.5)
    
    h_bits_str = format(h_level, f'0{hue_bits}b')
    s_bits_str = format(s_level, f'0{sat_bits}b')
    v_bits_str = format(v_level, f'0{val_bits}b')
    
    print(f"\nModule {idx} at ({i},{j}):")
    print(f"  H={h} -> h_level={h_level} -> {h_bits_str}")
    print(f"  S={s} -> s_level={s_level} -> {s_bits_str}")
    print(f"  V={v} -> v_level={v_level} -> {v_bits_str}")
    print(f"  Combined: {h_bits_str}{s_bits_str}{v_bits_str}")

print("\n" + "=" * 60)
print("Step 4: Original binary data")
print("=" * 60)

binary_data = text_to_binary(test_data)
print(f"Binary data length: {len(binary_data)}")
print(f"First 49 bits: {binary_data[:49]}")

print("\nGrouped by 7 bits:")
for i in range(7):
    start = i * 7
    end = start + 7
    bits = binary_data[start:end]
    h_bits = bits[:3]
    s_bits = bits[3:5]
    v_bits = bits[5:]
    print(f"  Module {i}: {bits} -> h={h_bits}, s={s_bits}, v={v_bits}")

print("\n" + "=" * 60)
print("Step 5: Full recognition with correct bins")
print("=" * 60)

result = recognizer.recognize_color_3d(color_barcode)
print(f"Module size: {result['module_size']}")
print(f"Detected hue_bins: {result['hue_bins']}")
print(f"Detected sat_bins: {result['sat_bins']}")
print(f"Detected val_bins: {result['val_bins']}")
print(f"Binary data length: {len(result['binary_data'])}")
print(f"Binary data: {result['binary_data'][:100]}...")

decoded = result['decoded_data']
print(f"\nDecoded data length: {len(decoded)}")
print(f"Original data: '{test_data}'")
print(f"Match: {decoded.rstrip(chr(0)) == test_data}")

print("\n" + "=" * 60)
print("Step 6: Manual decode with correct bins")
print("=" * 60)

hue_bins_correct = 8
sat_bins_correct = 4
val_bins_correct = 4

data_modules = recognizer._extract_color_data_modules(
    combined_grid, hue_bins_correct, sat_bins_correct, val_bins_correct
)

print(f"Data modules count: {len(data_modules)}")
print(f"First 10 data modules:")
for i in range(min(10, len(data_modules))):
    h, s, v = data_modules[i]
    print(f"  {i}: H={int(h)}, S={int(s)}, V={int(v)}")

binary_str = ''
for h_val, s_val, v_val in data_modules:
    h_val_int = int(h_val)
    s_val_int = int(s_val)
    v_val_int = int(v_val)
    
    h_level = int((h_val_int / 179.0) * (hue_bins_correct - 1) + 0.5)
    h_level = max(0, min(h_level, hue_bins_correct - 1))
    
    s_clamped = max(64, s_val_int)
    s_level = int(((s_clamped - 64) / 191.0) * (sat_bins_correct - 1) + 0.5)
    s_level = max(0, min(s_level, sat_bins_correct - 1))
    
    v_clamped = max(64, v_val_int)
    v_level = int(((v_clamped - 64) / 191.0) * (val_bins_correct - 1) + 0.5)
    v_level = max(0, min(v_level, val_bins_correct - 1))
    
    binary_str += format(h_level, f'0{hue_bits}b')
    binary_str += format(s_level, f'0{sat_bits}b')
    binary_str += format(v_level, f'0{val_bits}b')

print(f"\nManual decoded binary length: {len(binary_str)}")
print(f"Manual decoded binary: {binary_str[:100]}...")

manual_decoded = binary_to_text(binary_str)
print(f"\nManual decoded text: '{manual_decoded}'")
print(f"Match: {manual_decoded.rstrip(chr(0)) == test_data}")
