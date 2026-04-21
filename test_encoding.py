import sys
sys.path.insert(0, '.')
import numpy as np

from generator.planar_barcode import Planar3DBarcode
from config import Config

test_data = 'Hello 3D Barcode!'

print("=" * 60)
print("Test: Color Barcode Generation (before RGB conversion)")
print("=" * 60)

generator = Planar3DBarcode()

print(f"\nOriginal data: {test_data}")

grid_size = generator._calculate_min_grid_size(len(test_data) * 8, is_color=True)
print(f"Grid size: {grid_size}")

from utils import text_to_binary
binary_data = text_to_binary(test_data)
print(f"Binary data length: {len(binary_data)}")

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

data_positions = generator._data_module_positions(grid_size, grid_size, is_color=True)
print(f"\nData positions count: {len(data_positions)}")
print(f"First 10 data positions: {data_positions[:10]}")

barcode_grid = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)

barcode_grid = generator._create_color_finder_pattern(barcode_grid, (1, 1), 10)
barcode_grid = generator._create_color_finder_pattern(barcode_grid, (1, grid_size - 2), 10)
barcode_grid = generator._create_color_finder_pattern(barcode_grid, (grid_size - 2, 1), 10)

format_info = generator._encode_color_format_info(hue_bins, sat_bins, val_bins)
print(f"\nFormat info (H values): {format_info}")

barcode_grid[3, 0:2, 0] = format_info[:2]
barcode_grid[3, 0:2, 1] = 255
barcode_grid[3, 0:2, 2] = 255
barcode_grid[0:2, 3, 0] = format_info[2:]
barcode_grid[0:2, 3, 1] = 255
barcode_grid[0:2, 3, 2] = 255

module_idx = 0
bit_idx = 0

print(f"\n" + "=" * 60)
print("Encoding first 5 modules:")
print("=" * 60)

for i, j in data_positions[:5]:
    bits = binary_data[bit_idx:bit_idx + bits_per_module]
    
    if len(bits) < bits_per_module:
        bits = bits + '0' * (bits_per_module - len(bits))
    
    h_bits = bits[:hue_bits]
    s_bits = bits[hue_bits:hue_bits + sat_bits]
    v_bits = bits[hue_bits + sat_bits:]
    
    h_val = int(h_bits, 2)
    s_val = int(s_bits, 2)
    v_val = int(v_bits, 2)
    
    if hue_bins > 1:
        h = int((h_val / (hue_bins - 1)) * 179)
    else:
        h = 0
    
    if sat_bins > 1:
        s = int((s_val / (sat_bins - 1)) * 254) + 1
    else:
        s = 255
    
    if val_bins > 1:
        v = int((v_val / (val_bins - 1)) * 254) + 1
    else:
        v = 255
    
    print(f"\nModule {module_idx} at ({i},{j}):")
    print(f"  Bits: {bits}")
    print(f"  h_bits={h_bits} -> h_val={h_val} -> H={h}")
    print(f"  s_bits={s_bits} -> s_val={s_val} -> S={s}")
    print(f"  v_bits={v_bits} -> v_val={v_val} -> V={v}")
    
    barcode_grid[i, j] = [h, s, v]
    
    module_idx += 1
    bit_idx += bits_per_module

print(f"\n" + "=" * 60)
print("Grid after encoding (H, S, V values):")
print("=" * 60)

print("\nH grid:")
for i in range(grid_size):
    row = [f"{barcode_grid[i, j, 0]:3d}" for j in range(grid_size)]
    print("[" + " ".join(row) + "]")

print("\nS grid:")
for i in range(grid_size):
    row = [f"{barcode_grid[i, j, 1]:3d}" for j in range(grid_size)]
    print("[" + " ".join(row) + "]")

print("\nV grid:")
for i in range(grid_size):
    row = [f"{barcode_grid[i, j, 2]:3d}" for j in range(grid_size)]
    print("[" + " ".join(row) + "]")

print(f"\n" + "=" * 60)
print("Check data positions in grid:")
print("=" * 60)

for i, j in data_positions[:5]:
    h, s, v = barcode_grid[i, j]
    print(f"Position ({i},{j}): H={h}, S={s}, V={v}")
