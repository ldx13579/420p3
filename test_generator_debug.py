import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.planar_barcode import Planar3DBarcode
from config import Config
from utils import text_to_binary

test_data = 'Hello 3D Barcode!'

print("=" * 60)
print("Test: Generator Encoding Process Debug")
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
print(f"All data positions: {data_positions}")

print("\n" + "=" * 60)
print("Simulating encoding process:")
print("=" * 60)

barcode_grid = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)

finder_pattern = generator._create_color_finder_pattern()
barcode_grid[:3, :3] = finder_pattern
barcode_grid[:3, -3:] = finder_pattern
barcode_grid[-3:, :3] = finder_pattern

print(f"\nAfter finder patterns:")
print(f"  (0,4): H={barcode_grid[0,4,0]}, S={barcode_grid[0,4,1]}, V={barcode_grid[0,4,2]}")

alignment_pattern = generator._create_color_alignment_pattern()
mid_row, mid_col = grid_size // 2 - 1, grid_size // 2 - 1
if mid_row > 3 and mid_col > 3:
    barcode_grid[mid_row:mid_row+3, mid_col:mid_col+3] = alignment_pattern

print(f"\nAfter alignment pattern:")
print(f"  (0,4): H={barcode_grid[0,4,0]}, S={barcode_grid[0,4,1]}, V={barcode_grid[0,4,2]}")

format_info = generator._encode_color_format_info(hue_bins, sat_bins, val_bins)
print(f"\nFormat info: {format_info}")

barcode_grid[3, 0] = [format_info[0], 255, 255]
barcode_grid[3, 1] = [format_info[1], 255, 255]
barcode_grid[0, 3] = [format_info[2], 255, 255]
barcode_grid[1, 3] = [format_info[3], 255, 255]

print(f"\nAfter format info:")
print(f"  (0,4): H={barcode_grid[0,4,0]}, S={barcode_grid[0,4,1]}, V={barcode_grid[0,4,2]}")

print("\n" + "=" * 60)
print("Encoding data modules:")
print("=" * 60)

module_idx = 0
for i, j in data_positions:
    start = module_idx * bits_per_module
    
    if start >= len(binary_data):
        h_val, s_val, v_val = 0, 0, 0
    else:
        end = min(start + hue_bits, len(binary_data))
        h_bits = binary_data[start:end]
        if len(h_bits) < hue_bits:
            h_bits = h_bits + '0' * (hue_bits - len(h_bits))
        h_val = int(h_bits, 2)
        
        start_s = end
        end_s = min(start_s + sat_bits, len(binary_data))
        s_bits = binary_data[start_s:end_s]
        if len(s_bits) < sat_bits:
            s_bits = s_bits + '0' * (sat_bits - len(s_bits))
        s_val = int(s_bits, 2)
        
        start_v = end_s
        end_v = min(start_v + val_bits, len(binary_data))
        v_bits = binary_data[start_v:end_v]
        if len(v_bits) < val_bits:
            v_bits = v_bits + '0' * (val_bits - len(v_bits))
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
    
    if module_idx < 5:
        print(f"\nModule {module_idx} at ({i},{j}):")
        print(f"  h_val={h_val} -> H={h}")
        print(f"  s_val={s_val} -> S={s}")
        print(f"  v_val={v_val} -> V={v}")
    
    barcode_grid[i, j] = [h, s, v]
    
    if module_idx < 5:
        print(f"  After assignment: ({i},{j}) = [{barcode_grid[i,j,0]}, {barcode_grid[i,j,1]}, {barcode_grid[i,j,2]}]")
    
    module_idx += 1

print("\n" + "=" * 60)
print("Final grid values:")
print("=" * 60)

print(f"\n(0,4): H={barcode_grid[0,4,0]}, S={barcode_grid[0,4,1]}, V={barcode_grid[0,4,2]}")
print(f"(1,4): H={barcode_grid[1,4,0]}, S={barcode_grid[1,4,1]}, V={barcode_grid[1,4,2]}")
print(f"(2,3): H={barcode_grid[2,3,0]}, S={barcode_grid[2,3,1]}, V={barcode_grid[2,3,2]}")
print(f"(2,4): H={barcode_grid[2,4,0]}, S={barcode_grid[2,4,1]}, V={barcode_grid[2,4,2]}")
print(f"(3,2): H={barcode_grid[3,2,0]}, S={barcode_grid[3,2,1]}, V={barcode_grid[3,2,2]}")

print("\n" + "=" * 60)
print("Now testing actual encode_color_3d method:")
print("=" * 60)

color_barcode = generator.encode_color_3d(test_data)

from utils import extract_from_module_grid, remove_quiet_zone

quiet_zone = generator.quiet_zone * generator.module_size
barcode_no_quiet = remove_quiet_zone(color_barcode, quiet_zone)
hsv = cv2.cvtColor(barcode_no_quiet, cv2.COLOR_RGB2HSV)

h_grid = extract_from_module_grid(hsv[..., 0], generator.module_size)
s_grid = extract_from_module_grid(hsv[..., 1], generator.module_size)
v_grid = extract_from_module_grid(hsv[..., 2], generator.module_size)

print(f"\nExtracted from generated barcode:")
print(f"(0,4): H={int(h_grid[0,4])}, S={int(s_grid[0,4])}, V={int(v_grid[0,4])}")
print(f"(1,4): H={int(h_grid[1,4])}, S={int(s_grid[1,4])}, V={int(v_grid[1,4])}")
print(f"(2,3): H={int(h_grid[2,3])}, S={int(s_grid[2,3])}, V={int(v_grid[2,3])}")
print(f"(2,4): H={int(h_grid[2,4])}, S={int(s_grid[2,4])}, V={int(v_grid[2,4])}")
print(f"(3,2): H={int(h_grid[3,2])}, S={int(s_grid[3,2])}, V={int(v_grid[3,2])}")

print("\n" + "=" * 60)
print("Full H grid from generated barcode:")
print("=" * 60)
for i in range(h_grid.shape[0]):
    print(f"  {i}: {[int(x) for x in h_grid[i]]}")
