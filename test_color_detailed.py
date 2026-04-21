import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from config import Config
from utils import text_to_binary, binary_to_text

test_data = 'Hello 3D Barcode!'

print("=" * 60)
print("Step 1: Check format info encoding")
print("=" * 60)

generator = Planar3DBarcode()

hue_bins = Config.HSV_HUE_BINS
sat_bins = Config.HSV_SAT_BINS
val_bins = Config.HSV_VAL_BINS

print(f"hue_bins={hue_bins}, sat_bins={sat_bins}, val_bins={val_bins}")

h_idx = int(np.log2(hue_bins)) - 1
s_idx = int(np.log2(sat_bins)) - 1
v_idx = int(np.log2(val_bins)) - 1

print(f"h_idx={h_idx}, s_idx={s_idx}, v_idx={v_idx}")

format_value = (h_idx << 4) | (s_idx << 2) | v_idx
print(f"format_value (before min): {format_value}")

format_value = min(format_value, 15)
print(f"format_value (after min): {format_value}")

format_info = np.array([format_value * 16, 255, format_value * 16, 255], dtype=np.uint8)
print(f"format_info: {format_info}")

print("\n" + "=" * 60)
print("Step 2: Check quantize_hsv effect")
print("=" * 60)

test_hsv = np.array([
    [[0, 255, 255], [60, 255, 255], [120, 0, 128]],
    [[240, 0, 0], [255, 0, 0], [0, 0, 0]]
], dtype=np.uint8)

print(f"Original test HSV:\n{test_hsv}")

from utils import quantize_hsv
quantized = quantize_hsv(test_hsv, hue_bins, sat_bins, val_bins)
print(f"\nQuantized test HSV:\n{quantized}")

print("\n" + "=" * 60)
print("Step 3: Check actual barcode grid before RGB conversion")
print("=" * 60)

binary_data = text_to_binary(test_data)
print(f"Binary data length: {len(binary_data)}")

bits_per_module = int(np.log2(hue_bins)) + int(np.log2(sat_bins)) + int(np.log2(val_bins))
print(f"Bits per module: {bits_per_module}")

total_modules_needed = (len(binary_data) + bits_per_module - 1) // bits_per_module
print(f"Total modules needed: {total_modules_needed}")

side_length = generator._calculate_min_grid_size(total_modules_needed)
print(f"Grid side length: {side_length}")

rows, cols = side_length, side_length
barcode_grid = np.zeros((rows, cols, 3), dtype=np.uint8)

finder_pattern = generator._create_color_finder_pattern()
print(f"\nFinder pattern (H values only):")
print(finder_pattern[:, :, 0])

barcode_grid[:3, :3] = finder_pattern
barcode_grid[:3, -3:] = finder_pattern
barcode_grid[-3:, :3] = finder_pattern

format_info = generator._encode_color_format_info(hue_bins, sat_bins, val_bins)
print(f"\nFormat info to store: {format_info}")
print(f"Storing at barcode_grid[3, 0:2, 0] = {format_info[:2]}")
print(f"Storing at barcode_grid[0:2, 3, 0] = {format_info[2:4]}")

barcode_grid[3, 0:2, 0] = format_info[:2]
barcode_grid[0:2, 3, 0] = format_info[2:4]

print(f"\nBarcode grid after adding finder patterns and format info:")
print(f"Top-left 7x7 H values:")
print(barcode_grid[:7, :7, 0])

print("\n" + "=" * 60)
print("Step 4: Check after quantize_hsv")
print("=" * 60)

barcode_grid_quantized = quantize_hsv(barcode_grid, hue_bins, sat_bins, val_bins)
print(f"Top-left 7x7 H values (after quantize):")
print(barcode_grid_quantized[:7, :7, 0])

print("\n" + "=" * 60)
print("Step 5: Check after RGB conversion and back")
print("=" * 60)

barcode_grid_rgb = cv2.cvtColor(barcode_grid_quantized.astype(np.uint8), cv2.COLOR_HSV2RGB)
barcode_grid_hsv_back = cv2.cvtColor(barcode_grid_rgb, cv2.COLOR_RGB2HSV)

print(f"Top-left 7x7 H values (after RGB->HSV back):")
print(barcode_grid_hsv_back[:7, :7, 0])

print("\n" + "=" * 60)
print("Step 6: Check full encode/decode cycle")
print("=" * 60)

color_barcode = generator.encode_color_3d(test_data)
print(f"Color barcode shape: {color_barcode.shape}")

print("\nDecoding...")
recognizer = PlanarRecognizer()

hsv = cv2.cvtColor(color_barcode, cv2.COLOR_RGB2HSV)
print(f"HSV shape: {hsv.shape}")

module_size = 10
h_grid = recognizer._extract_grid_single(hsv[..., 0], module_size)
s_grid = recognizer._extract_grid_single(hsv[..., 1], module_size)
v_grid = recognizer._extract_grid_single(hsv[..., 2], module_size)

print(f"\nH grid shape: {h_grid.shape}")
print(f"H grid (full):")
print(h_grid)

print(f"\nS grid (full):")
print(s_grid)

print(f"\nV grid (full):")
print(v_grid)

print("\n" + "=" * 60)
print("Step 7: Check data module positions")
print("=" * 60)

data_positions = generator._data_module_positions(rows, cols)
print(f"Data positions ({len(data_positions)}): {data_positions}")

print("\nFirst 10 data modules from encoded grid:")
for idx, (i, j) in enumerate(data_positions[:10]):
    h = barcode_grid_quantized[i, j, 0]
    s = barcode_grid_quantized[i, j, 1]
    v = barcode_grid_quantized[i, j, 2]
    print(f"  ({i},{j}): H={h}, S={s}, V={v}")

print("\n" + "=" * 60)
print("Step 8: Check encoding of first data module")
print("=" * 60)

hue_bits = int(np.log2(hue_bins))
sat_bits = int(np.log2(sat_bins))
val_bits = int(np.log2(val_bins))

print(f"hue_bits={hue_bits}, sat_bits={sat_bits}, val_bits={val_bits}")

first_module_start = 0
first_module_end = min(first_module_start + hue_bits, len(binary_data))
first_h_bits = binary_data[first_module_start:first_module_end]
print(f"\nFirst module:")
print(f"  H bits: positions {first_module_start}-{first_module_end-1}: {first_h_bits}")

if len(first_h_bits) < hue_bits:
    first_h_bits = first_h_bits + '0' * (hue_bits - len(first_h_bits))
    print(f"  H bits (padded): {first_h_bits}")

first_h_val = int(first_h_bits, 2)
print(f"  H value: {first_h_val}")
print(f"  H encoded: {int((first_h_val / hue_bins) * 180)}")

first_s_start = first_module_end
first_s_end = min(first_s_start + sat_bits, len(binary_data))
first_s_bits = binary_data[first_s_start:first_s_end]
print(f"  S bits: positions {first_s_start}-{first_s_end-1}: {first_s_bits}")

if len(first_s_bits) < sat_bits:
    first_s_bits = first_s_bits + '0' * (sat_bits - len(first_s_bits))
    
first_s_val = int(first_s_bits, 2)
print(f"  S value: {first_s_val}")
print(f"  S encoded: {int((first_s_val / sat_bins) * 255)}")

first_v_start = first_s_end
first_v_end = min(first_v_start + val_bits, len(binary_data))
first_v_bits = binary_data[first_v_start:first_v_end]
print(f"  V bits: positions {first_v_start}-{first_v_end-1}: {first_v_bits}")

if len(first_v_bits) < val_bits:
    first_v_bits = first_v_bits + '0' * (val_bits - len(first_v_bits))
    
first_v_val = int(first_v_bits, 2)
print(f"  V value: {first_v_val}")
print(f"  V encoded: {int((first_v_val / val_bins) * 255)}")

print(f"\nFirst data position: {data_positions[0]}")
i, j = data_positions[0]
print(f"Actual in grid: H={barcode_grid_quantized[i, j, 0]}, S={barcode_grid_quantized[i, j, 1]}, V={barcode_grid_quantized[i, j, 2]}")

print("\n" + "=" * 60)
print("Step 9: Check expected vs actual binary")
print("=" * 60)

print(f"Original binary (first 50 bits): {binary_data[:50]}")

print("\nLet's manually decode first 3 modules:")
for module_idx in range(min(3, len(data_positions))):
    i, j = data_positions[module_idx]
    h = barcode_grid_quantized[i, j, 0]
    s = barcode_grid_quantized[i, j, 1]
    v = barcode_grid_quantized[i, j, 2]
    
    h_val = int(round(h * hue_bins / 180))
    s_val = int(round(s * sat_bins / 255))
    v_val = int(round(v * val_bins / 255))
    
    h_bits = format(h_val, f'0{hue_bits}b')
    s_bits = format(s_val, f'0{sat_bits}b')
    v_bits = format(v_val, f'0{val_bits}b')
    
    print(f"  Module {module_idx} ({i},{j}):")
    print(f"    H={h} -> val={h_val} -> bits={h_bits}")
    print(f"    S={s} -> val={s_val} -> bits={s_bits}")
    print(f"    V={v} -> val={v_val} -> bits={v_bits}")
    print(f"    Combined: {h_bits}{s_bits}{v_bits}")
