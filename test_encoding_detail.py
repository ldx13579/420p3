import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.planar_barcode import Planar3DBarcode
from config import Config
from utils import text_to_binary

test_data = 'Hello 3D Barcode!'

print("=" * 60)
print("Test: Color Barcode Encoding Details")
print("=" * 60)

generator = Planar3DBarcode()

binary_data = text_to_binary(test_data)
print(f"Binary data length: {len(binary_data)}")
print(f"First 50 bits: {binary_data[:50]}")

hue_bins = Config.HSV_HUE_BINS
sat_bins = Config.HSV_SAT_BINS
val_bins = Config.HSV_VAL_BINS

hue_bits = int(np.log2(hue_bins))
sat_bits = int(np.log2(sat_bins))
val_bits = int(np.log2(val_bins))
bits_per_module = hue_bits + sat_bits + val_bits

print(f"\nhue_bins={hue_bins}, sat_bins={sat_bins}, val_bins={val_bins}")
print(f"hue_bits={hue_bits}, sat_bits={sat_bits}, val_bits={val_bits}")
print(f"bits_per_module={bits_per_module}")

grid_size = 8
data_positions = generator._data_module_positions(grid_size, grid_size)
print(f"\nData positions count: {len(data_positions)}")
print(f"First 5 data positions: {data_positions[:5]}")

print("\n" + "=" * 60)
print("First 5 modules encoding:")
print("=" * 60)

for module_idx in range(min(5, len(data_positions))):
    pos = data_positions[module_idx]
    
    start = module_idx * bits_per_module
    end = min(start + bits_per_module, len(binary_data))
    bits = binary_data[start:end]
    
    if len(bits) < bits_per_module:
        bits = bits + '0' * (bits_per_module - len(bits))
    
    h_bits = bits[:hue_bits]
    s_bits = bits[hue_bits:hue_bits + sat_bits]
    v_bits = bits[hue_bits + sat_bits:]
    
    h_val = int(h_bits, 2)
    s_val = int(s_bits, 2)
    v_val = int(v_bits, 2)
    
    if hue_bins > 1:
        h_encoded = int((h_val / (hue_bins - 1)) * 179)
    else:
        h_encoded = 0
    
    if sat_bins > 1:
        s_encoded = int((s_val / (sat_bins - 1)) * 254) + 1
    else:
        s_encoded = 255
    
    if val_bins > 1:
        v_encoded = int((v_val / (val_bins - 1)) * 254) + 1
    else:
        v_encoded = 255
    
    print(f"\nModule {module_idx} at position {pos}:")
    print(f"  Bits: {bits}")
    print(f"  h_bits={h_bits} -> h_val={h_val} -> H_encoded={h_encoded}")
    print(f"  s_bits={s_bits} -> s_val={s_val} -> S_encoded={s_encoded}")
    print(f"  v_bits={v_bits} -> v_val={v_val} -> V_encoded={v_encoded}")

print("\n" + "=" * 60)
print("Actual grid values (from generated barcode):")
print("=" * 60)

color_barcode = generator.encode_color_3d(test_data)
print(f"Generated barcode shape: {color_barcode.shape}")

module_size = 10
hsv = cv2.cvtColor(color_barcode, cv2.COLOR_RGB2HSV)

h_grid = []
s_grid = []
v_grid = []

for i in range(grid_size):
    h_row = []
    s_row = []
    v_row = []
    for j in range(grid_size):
        y = (i + 1) * module_size
        x = (j + 1) * module_size
        h_val = int(hsv[y, x, 0])
        s_val = int(hsv[y, x, 1])
        v_val = int(hsv[y, x, 2])
        h_row.append(h_val)
        s_row.append(s_val)
        v_row.append(v_val)
    h_grid.append(h_row)
    s_grid.append(s_row)
    v_grid.append(v_row)

print("\nH grid:")
for i, row in enumerate(h_grid):
    print(f"  {i}: {row}")

print("\nS grid:")
for i, row in enumerate(s_grid):
    print(f"  {i}: {row}")

print("\nV grid:")
for i, row in enumerate(v_grid):
    print(f"  {i}: {row}")

print("\n" + "=" * 60)
print("Comparison for first 5 modules:")
print("=" * 60)

for module_idx in range(min(5, len(data_positions))):
    pos = data_positions[module_idx]
    i, j = pos
    
    actual_h = h_grid[i][j]
    actual_s = s_grid[i][j]
    actual_v = v_grid[i][j]
    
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
    
    h_match = actual_h == expected_h
    s_match = actual_s == expected_s
    v_match = actual_v == expected_v
    
    print(f"\nModule {module_idx} at ({i},{j}):")
    print(f"  Expected: H={expected_h}, S={expected_s}, V={expected_v}")
    print(f"  Actual:   H={actual_h}, S={actual_s}, V={actual_v}")
    print(f"  Match: H={h_match}, S={s_match}, V={v_match}")
