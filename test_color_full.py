import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from config import Config
from utils import text_to_binary, extract_from_module_grid, remove_quiet_zone

test_data = 'Hello 3D Barcode!'

print("=" * 60)
print("Test: Color Barcode Full Pipeline")
print("=" * 60)

generator = Planar3DBarcode()
recognizer = PlanarRecognizer()

print(f"\nOriginal data: '{test_data}'")

color_barcode = generator.encode_color_3d(test_data)
print(f"\nGenerated barcode shape: {color_barcode.shape}")

print("\n" + "=" * 60)
print("Step 1: Check grid before RGB conversion")
print("=" * 60)

binary_data = text_to_binary(test_data)
hue_bins = Config.HSV_HUE_BINS
sat_bins = Config.HSV_SAT_BINS
val_bins = Config.HSV_VAL_BINS

hue_bits = int(np.log2(hue_bins))
sat_bits = int(np.log2(sat_bins))
val_bits = int(np.log2(val_bins))
bits_per_module = hue_bits + sat_bits + val_bits

grid_size = 8
data_positions = generator._data_module_positions(grid_size, grid_size)

print(f"Data positions count: {len(data_positions)}")
print(f"First 5 data positions: {data_positions[:5]}")

print(f"\nExpected encoding for first 5 modules:")
for module_idx in range(min(5, len(data_positions))):
    start = module_idx * bits_per_module
    end = min(start + bits_per_module, len(binary_data))
    bits = binary_data[start:end]
    if len(bits) < bits_per_module:
        bits = bits + '0' * (bits_per_module - len(bits))
    
    h_val = int(bits[:hue_bits], 2)
    s_val = int(bits[hue_bits:hue_bits + sat_bits], 2)
    v_val = int(bits[hue_bits + sat_bits:], 2)
    
    h = int((h_val / (hue_bins - 1)) * 179) if hue_bins > 1 else 0
    s = int((s_val / (sat_bins - 1)) * 254) + 1 if sat_bins > 1 else 255
    v = int((v_val / (val_bins - 1)) * 254) + 1 if val_bins > 1 else 255
    
    print(f"  Module {module_idx} at {data_positions[module_idx]}: bits={bits} -> (H={h}, S={s}, V={v})")

print("\n" + "=" * 60)
print("Step 2: Extract grid from generated barcode")
print("=" * 60)

quiet_zone = generator.quiet_zone * generator.module_size
print(f"Quiet zone size: {quiet_zone}")

barcode_no_quiet = remove_quiet_zone(color_barcode, quiet_zone)
print(f"Barcode without quiet zone shape: {barcode_no_quiet.shape}")

hsv = cv2.cvtColor(barcode_no_quiet, cv2.COLOR_RGB2HSV)

module_size = generator.module_size
print(f"Module size: {module_size}")

h_grid = extract_from_module_grid(hsv[..., 0], module_size)
s_grid = extract_from_module_grid(hsv[..., 1], module_size)
v_grid = extract_from_module_grid(hsv[..., 2], module_size)

print(f"\nExtracted grid size: {h_grid.shape}")

print("\nH grid:")
for i in range(h_grid.shape[0]):
    print(f"  {i}: {[int(x) for x in h_grid[i]]}")

print("\nS grid:")
for i in range(s_grid.shape[0]):
    print(f"  {i}: {[int(x) for x in s_grid[i]]}")

print("\nV grid:")
for i in range(v_grid.shape[0]):
    print(f"  {i}: {[int(x) for x in v_grid[i]]}")

print("\n" + "=" * 60)
print("Step 3: Compare expected vs actual for first 5 modules")
print("=" * 60)

for module_idx in range(min(5, len(data_positions))):
    pos = data_positions[module_idx]
    i, j = pos
    
    start = module_idx * bits_per_module
    end = min(start + bits_per_module, len(binary_data))
    bits = binary_data[start:end]
    if len(bits) < bits_per_module:
        bits = bits + '0' * (bits_per_module - len(bits))
    
    h_val = int(bits[:hue_bits], 2)
    s_val = int(bits[hue_bits:hue_bits + sat_bits], 2)
    v_val = int(bits[hue_bits + sat_bits:], 2)
    
    expected_h = int((h_val / (hue_bins - 1)) * 179) if hue_bins > 1 else 0
    expected_s = int((s_val / (sat_bins - 1)) * 254) + 1 if sat_bins > 1 else 255
    expected_v = int((v_val / (val_bins - 1)) * 254) + 1 if val_bins > 1 else 255
    
    actual_h = int(h_grid[i, j])
    actual_s = int(s_grid[i, j])
    actual_v = int(v_grid[i, j])
    
    h_match = abs(actual_h - expected_h) < 5
    s_match = abs(actual_s - expected_s) < 5
    v_match = abs(actual_v - expected_v) < 5
    
    print(f"\nModule {module_idx} at ({i},{j}):")
    print(f"  Expected: H={expected_h}, S={expected_s}, V={expected_v}")
    print(f"  Actual:   H={actual_h}, S={actual_s}, V={actual_v}")
    print(f"  Match: H={h_match}, S={s_match}, V={v_match}")

print("\n" + "=" * 60)
print("Step 4: Full recognition test")
print("=" * 60)

result = recognizer.recognize_color_3d(color_barcode)
print(f"Module size: {result['module_size']}")
print(f"Hue bins: {result['hue_bins']}")
print(f"Sat bins: {result['sat_bins']}")
print(f"Val bins: {result['val_bins']}")
print(f"Binary data length: {len(result['binary_data'])}")

decoded = result['decoded_data']
print(f"\nDecoded data (repr): {repr(decoded)}")
print(f"Original data: '{test_data}'")
print(f"Match: {decoded.rstrip(chr(0)) == test_data}")
