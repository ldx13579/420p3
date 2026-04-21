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
print("Test: Color Barcode Encode/Decode")
print("=" * 60)

generator = Planar3DBarcode()
recognizer = PlanarRecognizer()

print(f"\nOriginal data: {test_data}")

color_barcode = generator.encode_color_3d(test_data)
print(f"Color barcode shape: {color_barcode.shape}")

hsv = cv2.cvtColor(color_barcode, cv2.COLOR_RGB2HSV)

module_size = 10

h_grid = recognizer._extract_grid_single(hsv[..., 0], module_size)
s_grid = recognizer._extract_grid_single(hsv[..., 1], module_size)
v_grid = recognizer._extract_grid_single(hsv[..., 2], module_size)

print(f"\nGrid size: {h_grid.shape}")

print("\nH grid:")
print(h_grid)

print("\nS grid:")
print(s_grid)

print("\nV grid:")
print(v_grid)

combined_grid = np.stack([h_grid, s_grid, v_grid], axis=-1)

print("\n" + "=" * 60)
print("Step 1: Check color finder patterns")
print("=" * 60)

finder_patterns = recognizer._detect_color_finder_patterns(combined_grid)
print(f"Finder patterns found: {finder_patterns}")

print("\n" + "=" * 60)
print("Step 2: Check format info decoding")
print("=" * 60)

format_info = recognizer._decode_color_format_info(combined_grid)
print(f"Format info: {format_info}")

print(f"  Expected: hue_bins={Config.HSV_HUE_BINS}, sat_bins={Config.HSV_SAT_BINS}, val_bins={Config.HSV_VAL_BINS}")

print("\n" + "=" * 60)
print("Step 3: Check data module extraction")
print("=" * 60)

data_modules = recognizer._extract_color_data_modules(
    combined_grid, 
    format_info['hue_bins'], 
    format_info['sat_bins'], 
    format_info['val_bins']
)

print(f"Data modules count: {len(data_modules)}")
print(f"First 10 data modules:")
for i, (h, s, v) in enumerate(data_modules[:10]):
    print(f"  {i}: H={h}, S={s}, V={v}")

print("\n" + "=" * 60)
print("Step 4: Check binary conversion")
print("=" * 60)

binary_data = recognizer._color_to_binary(
    data_modules,
    format_info['hue_bins'],
    format_info['sat_bins'],
    format_info['val_bins']
)

print(f"Binary data length: {len(binary_data)}")
print(f"First 100 bits: {binary_data[:100]}")

original_binary = text_to_binary(test_data)
print(f"\nOriginal binary length: {len(original_binary)}")
print(f"Original first 100 bits: {original_binary[:100]}")

print("\n" + "=" * 60)
print("Step 5: Check encoding of first few modules")
print("=" * 60)

hue_bins = Config.HSV_HUE_BINS
sat_bins = Config.HSV_SAT_BINS
val_bins = Config.HSV_VAL_BINS

hue_bits = int(np.log2(hue_bins))
sat_bits = int(np.log2(sat_bins))
val_bits = int(np.log2(val_bins))
bits_per_module = hue_bits + sat_bits + val_bits

print(f"hue_bits={hue_bits}, sat_bits={sat_bits}, val_bits={val_bits}")
print(f"bits_per_module={bits_per_module}")

print("\nFirst 3 modules encoding:")
for module_idx in range(min(3, len(data_modules))):
    start = module_idx * bits_per_module
    
    end = min(start + hue_bits, len(original_binary))
    h_bits_orig = original_binary[start:end]
    if len(h_bits_orig) < hue_bits:
        h_bits_orig = h_bits_orig + '0' * (hue_bits - len(h_bits_orig))
    h_val_orig = int(h_bits_orig, 2)
    
    start_s = end
    end_s = min(start_s + sat_bits, len(original_binary))
    s_bits_orig = original_binary[start_s:end_s]
    if len(s_bits_orig) < sat_bits:
        s_bits_orig = s_bits_orig + '0' * (sat_bits - len(s_bits_orig))
    s_val_orig = int(s_bits_orig, 2)
    
    start_v = end_s
    end_v = min(start_v + val_bits, len(original_binary))
    v_bits_orig = original_binary[start_v:end_v]
    if len(v_bits_orig) < val_bits:
        v_bits_orig = v_bits_orig + '0' * (val_bits - len(v_bits_orig))
    v_val_orig = int(v_bits_orig, 2)
    
    h_encoded = int((h_val_orig / (hue_bins - 1)) * 180) if hue_bins > 1 else 0
    s_encoded = int((s_val_orig / (sat_bins - 1)) * 255) if sat_bins > 1 else 255
    v_encoded = int((v_val_orig / (val_bins - 1)) * 255) if val_bins > 1 else 255
    
    h_actual, s_actual, v_actual = data_modules[module_idx]
    
    print(f"\n  Module {module_idx}:")
    print(f"    Original bits: {h_bits_orig}{s_bits_orig}{v_bits_orig}")
    print(f"    Original values: h_val={h_val_orig}, s_val={s_val_orig}, v_val={v_val_orig}")
    print(f"    Expected encoded: H={h_encoded}, S={s_encoded}, V={v_encoded}")
    print(f"    Actual in grid:  H={h_actual}, S={s_actual}, V={v_actual}")

print("\n" + "=" * 60)
print("Step 6: Full recognition")
print("=" * 60)

result = recognizer.recognize_color_3d(color_barcode)
print(f"Module size: {result['module_size']}")
print(f"Binary data length: {len(result['binary_data'])}")

decoded = result['decoded_data']
print(f"Decoded data length: {len(decoded)}")
print(f"Decoded data (repr): {repr(decoded)}")
print(f"Decoded data (hex): {decoded.encode('latin1').hex()}")

print(f"\nOriginal: {test_data}")
print(f"Match: {decoded.rstrip(chr(0)) == test_data}")
