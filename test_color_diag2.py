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
print("Step 1: Check format info encoding/decoding")
print("=" * 60)

generator = Planar3DBarcode()
recognizer = PlanarRecognizer()

hue_bins = Config.HSV_HUE_BINS
sat_bins = Config.HSV_SAT_BINS
val_bins = Config.HSV_VAL_BINS

print(f"hue_bins={hue_bins}, sat_bins={sat_bins}, val_bins={val_bins}")

h_idx = int(np.log2(hue_bins)) - 1
s_idx = int(np.log2(sat_bins)) - 1
v_idx = int(np.log2(val_bins)) - 1

print(f"h_idx={h_idx}, s_idx={s_idx}, v_idx={v_idx}")

format_value = (h_idx << 4) | (s_idx << 2) | v_idx
format_value = min(format_value, 15)
print(f"format_value: {format_value}")

format_info = np.array([format_value * 10, 170, format_value * 10, 170], dtype=np.uint8)
print(f"Encoded format_info: {format_info}")

print("\nDecoding format_info[0]:")
print(f"  format_info[0] = {format_info[0]}")
print(f"  format_info[0] // 10 = {format_info[0] // 10}")

decoded_h_idx = (format_value >> 4) & 0x3
decoded_s_idx = (format_value >> 2) & 0x3
decoded_v_idx = format_value & 0x3

print(f"  decoded h_idx={decoded_h_idx} -> hue_bins={2 ** (decoded_h_idx + 1)}")
print(f"  decoded s_idx={decoded_s_idx} -> sat_bins={2 ** (decoded_s_idx + 1)}")
print(f"  decoded v_idx={decoded_v_idx} -> val_bins={2 ** (decoded_v_idx + 1)}")

print("\n" + "=" * 60)
print("Step 2: Full encode/decode cycle")
print("=" * 60)

color_barcode = generator.encode_color_3d(test_data)
print(f"Color barcode shape: {color_barcode.shape}")

hsv = cv2.cvtColor(color_barcode, cv2.COLOR_RGB2HSV)
print(f"HSV shape: {hsv.shape}")

module_size = 10

h_grid = recognizer._extract_grid_single(hsv[..., 0], module_size)
s_grid = recognizer._extract_grid_single(hsv[..., 1], module_size)
v_grid = recognizer._extract_grid_single(hsv[..., 2], module_size)

print(f"\nGrid size: {h_grid.shape}")

print("\nH grid (full):")
print(h_grid)

print("\nS grid (full):")
print(s_grid)

print("\nV grid (full):")
print(v_grid)

print("\n" + "=" * 60)
print("Step 3: Check data module positions")
print("=" * 60)

data_positions = generator._data_module_positions(h_grid.shape[0], h_grid.shape[1])
print(f"Data positions count: {len(data_positions)}")
print(f"Data positions: {data_positions}")

print("\n" + "=" * 60)
print("Step 4: Check encoding of first few modules")
print("=" * 60)

binary_data = text_to_binary(test_data)
print(f"Binary data length: {len(binary_data)}")
print(f"First 70 bits: {binary_data[:70]}")

bits_per_module = int(np.log2(hue_bins)) + int(np.log2(sat_bins)) + int(np.log2(val_bins))
print(f"\nBits per module: {bits_per_module}")

hue_bits = int(np.log2(hue_bins))
sat_bits = int(np.log2(sat_bins))
val_bits = int(np.log2(val_bins))

print(f"hue_bits={hue_bits}, sat_bits={sat_bits}, val_bits={val_bits}")

print("\nFirst 3 modules:")
for module_idx in range(min(3, len(data_positions))):
    start = module_idx * bits_per_module
    
    end = min(start + hue_bits, len(binary_data))
    h_bits = binary_data[start:end]
    if len(h_bits) < hue_bits:
        h_bits = h_bits + '0' * (hue_bits - len(h_bits))
    h_val = int(h_bits, 2)
    h_encoded = int((h_val / hue_bins) * 180)
    
    start_s = end
    end_s = min(start_s + sat_bits, len(binary_data))
    s_bits = binary_data[start_s:end_s]
    if len(s_bits) < sat_bits:
        s_bits = s_bits + '0' * (sat_bits - len(s_bits))
    s_val = int(s_bits, 2)
    s_encoded = int((s_val / sat_bins) * 255) if sat_bins > 1 else 255
    
    start_v = end_s
    end_v = min(start_v + val_bits, len(binary_data))
    v_bits = binary_data[start_v:end_v]
    if len(v_bits) < val_bits:
        v_bits = v_bits + '0' * (val_bits - len(v_bits))
    v_val = int(v_bits, 2)
    v_encoded = int((v_val / val_bins) * 255) if val_bins > 1 else 255
    
    i, j = data_positions[module_idx]
    
    print(f"\n  Module {module_idx} at ({i},{j}):")
    print(f"    Expected: H={h_encoded} (h_val={h_val}, bits={h_bits})")
    print(f"              S={s_encoded} (s_val={s_val}, bits={s_bits})")
    print(f"              V={v_encoded} (v_val={v_val}, bits={v_bits})")
    print(f"    Actual:   H={h_grid[i, j]}, S={s_grid[i, j]}, V={v_grid[i, j]}")

print("\n" + "=" * 60)
print("Step 5: Check color finder pattern detection")
print("=" * 60)

combined_grid = np.stack([h_grid, s_grid, v_grid], axis=-1)

print(f"Top-left 3x3 H values:")
print(h_grid[:3, :3])

print(f"\nTop-left 3x3 S values:")
print(s_grid[:3, :3])

print(f"\nTop-left 3x3 V values:")
print(v_grid[:3, :3])

print("\nChecking finder pattern at top-left:")
corner_hues = [
    h_grid[0, 0], h_grid[0, 2],
    h_grid[2, 0], h_grid[2, 2]
]
center_hue = h_grid[1, 1]

print(f"  Corner hues: {corner_hues}")
print(f"  Center hue: {center_hue}")
print(f"  Expected: corners ~0, center ~60 (quantized to ~44)")

print(f"\n  Check corner hues: {[abs(h - 0) < 20 for h in corner_hues]}")
print(f"  Check center hue: {abs(center_hue - 60) < 20}")

print("\n" + "=" * 60)
print("Step 6: Check format info decoding")
print("=" * 60)

print(f"Grid[3, 0, 0] (H): {h_grid[3, 0]}")
print(f"Grid[3, 1, 0] (H): {h_grid[3, 1]}")
print(f"Grid[0, 3, 0] (H): {h_grid[0, 3]}")
print(f"Grid[1, 3, 0] (H): {h_grid[1, 3]}")

format_region = h_grid[3, 0:2]
print(f"\nFormat region: {format_region}")

if len(format_region) >= 1:
    format_value_decoded = format_region[0] // 10
    print(f"Format value (//10): {format_value_decoded}")
    
    decoded_h_idx = (format_value_decoded >> 4) & 0x3
    decoded_s_idx = (format_value_decoded >> 2) & 0x3
    decoded_v_idx = format_value_decoded & 0x3
    
    print(f"  h_idx={decoded_h_idx} -> hue_bins={2 ** (decoded_h_idx + 1)}")
    print(f"  s_idx={decoded_s_idx} -> sat_bins={2 ** (decoded_s_idx + 1)}")
    print(f"  v_idx={decoded_v_idx} -> val_bins={2 ** (decoded_v_idx + 1)}")
