import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from config import Config
from utils import text_to_binary, binary_to_text

test_data = 'Hello 3D Barcode!'

print(f"Test data: {repr(test_data)}")
print(f"Test data length: {len(test_data)}")

binary_data = text_to_binary(test_data)
print(f"\nOriginal binary length: {len(binary_data)}")
print(f"First 100 bits: {binary_data[:100]}")

generator = Planar3DBarcode()
color_barcode = generator.encode_color_3d(test_data)
print(f"\nColor barcode shape: {color_barcode.shape}")

print("\n=== Color barcode sample (RGB) ===")
print(f"Top-left 3x3 corner (row 0-2, col 0-2):")
for i in range(3):
    for j in range(3):
        r, g, b = color_barcode[i, j]
        print(f"  ({i},{j}): RGB=({r},{g},{b})")

print("\n=== Converting to HSV ===")
hsv = cv2.cvtColor(color_barcode, cv2.COLOR_RGB2HSV)
print(f"HSV shape: {hsv.shape}")

print("\nTop-left 3x3 corner (HSV):")
for i in range(3):
    for j in range(3):
        h, s, v = hsv[i, j]
        print(f"  ({i},{j}): HSV=({h},{s},{v})")

recognizer = PlanarRecognizer()

print("\n=== Checking color finder pattern detection ===")
print(f"Expected: corners have H ~ 0 (red), center has H ~ 60 (yellow)")

print("\n=== Checking grid extraction ===")
module_size = 10

h_grid = recognizer._extract_grid_single(hsv[..., 0], module_size)
s_grid = recognizer._extract_grid_single(hsv[..., 1], module_size)
v_grid = recognizer._extract_grid_single(hsv[..., 2], module_size)

print(f"H grid shape: {h_grid.shape}")
print(f"S grid shape: {s_grid.shape}")
print(f"V grid shape: {v_grid.shape}")

print("\nH grid sample (top-left 7x7):")
print(h_grid[:7, :7])

combined_grid = np.stack([h_grid, s_grid, v_grid], axis=-1)

print("\n=== Checking color data module encoding ===")

print(f"Config.HSV_HUE_BINS: {Config.HSV_HUE_BINS}")
print(f"Config.HSV_SAT_BINS: {Config.HSV_SAT_BINS}")
print(f"Config.HSV_VAL_BINS: {Config.HSV_VAL_BINS}")

bits_per_module = (
    np.log2(Config.HSV_HUE_BINS) +
    np.log2(Config.HSV_SAT_BINS) +
    np.log2(Config.HSV_VAL_BINS)
)
print(f"Bits per module: {bits_per_module}")

num_modules_needed = int(np.ceil(len(binary_data) / bits_per_module))
print(f"Modules needed: {num_modules_needed}")

print("\n=== Let's trace through encoding ===")
print(f"Original data: {repr(test_data)}")

from generator.planar_barcode import Planar3DBarcode

print("\n=== Generator's _data_module_positions ===")
data_positions = generator._data_module_positions(7, 7)
print(f"Data positions count: {len(data_positions)}")
print(f"First 10 positions: {data_positions[:10]}")

print("\n=== Checking encoded data modules ===")

barcode_rgb = generator.encode_color_3d(test_data)
barcode_hsv = cv2.cvtColor(barcode_rgb, cv2.COLOR_RGB2HSV)

h_grid = recognizer._extract_grid_single(barcode_hsv[..., 0], module_size)
s_grid = recognizer._extract_grid_single(barcode_hsv[..., 1], module_size)
v_grid = recognizer._extract_grid_single(barcode_hsv[..., 2], module_size)

data_positions = generator._data_module_positions(h_grid.shape[0], h_grid.shape[1])
print(f"Grid size: {h_grid.shape}")
print(f"Data positions: {len(data_positions)}")

print("\nFirst 10 data modules (H, S, V):")
for idx, (i, j) in enumerate(data_positions[:10]):
    h = h_grid[i, j]
    s = s_grid[i, j]
    v = v_grid[i, j]
    print(f"  Position ({i},{j}): H={h}, S={s}, V={v}")

print("\n=== Checking format info ===")
print(f"Grid[3, 0, 0] (H): {h_grid[3, 0]}")
print(f"Grid[3, 1, 0] (H): {h_grid[3, 1]}")

format_region = h_grid[3, 0:2]
print(f"Format region: {format_region}")

if len(format_region) >= 1:
    format_value = format_region[0] // 16
    print(f"Format value: {format_value}")
    
    h_idx = (format_value >> 4) & 0x3
    s_idx = (format_value >> 2) & 0x3
    v_idx = format_value & 0x3
    
    print(f"  h_idx: {h_idx} -> hue_bins: {2 ** (h_idx + 1)}")
    print(f"  s_idx: {s_idx} -> sat_bins: {2 ** (s_idx + 1)}")
    print(f"  v_idx: {v_idx} -> val_bins: {2 ** (v_idx + 1)}")

print("\n=== Checking generator's _encode_color_format_info ===")
print(f"Looking at generator code...")
