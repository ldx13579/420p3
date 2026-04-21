import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.stereoscopic_barcode import Stereoscopic3DBarcode
from recognition.stereoscopic_recognizer import StereoscopicRecognizer
from utils import text_to_binary, binary_to_text, remove_quiet_zone, extract_from_module_grid

test_data = 'Hello'

print("=" * 60)
print("Stereoscopic 3D Barcode - Encoding/Decoding Trace")
print("=" * 60)

print(f"\nTest data: '{test_data}'")

binary_data = text_to_binary(test_data)
print(f"\nBinary data ({len(binary_data)} bits):")
print(f"  {binary_data}")

print(f"\nCharacter breakdown:")
for i, c in enumerate(test_data):
    char_bits = binary_data[i*8:(i+1)*8]
    print(f"  '{c}' (ord={ord(c)}) -> {char_bits}")

stereo_gen = Stereoscopic3DBarcode()
bits_per_module = int(np.log2(stereo_gen.depth_levels))
print(f"\nBits per module: {bits_per_module} (depth_levels={stereo_gen.depth_levels})")

total_modules_needed = (len(binary_data) + bits_per_module - 1) // bits_per_module
print(f"Modules needed: {total_modules_needed}")

print(f"\n" + "=" * 60)
print("Step 1: Manual encoding trace")
print("=" * 60)

depth_values = []
for module_idx in range(total_modules_needed):
    start = module_idx * bits_per_module
    end = min(start + bits_per_module, len(binary_data))
    bits = binary_data[start:end]
    if len(bits) < bits_per_module:
        bits = bits + '0' * (bits_per_module - len(bits))
    depth_value = int(bits, 2)
    depth_values.append(depth_value)
    print(f"  Module {module_idx}: bits={bits} -> depth_value={depth_value}")

print(f"\nExpected depth values: {depth_values}")

print(f"\n" + "=" * 60)
print("Step 2: Generate barcode and extract grid")
print("=" * 60)

intensity_map, depth_map, _ = stereo_gen.encode_stereoscopic_3d(test_data, add_noise=False)

module_size = stereo_gen.module_size
quiet_zone = stereo_gen.quiet_zone
quiet_pixels = quiet_zone * module_size

intensity_no_quiet = remove_quiet_zone(intensity_map, quiet_pixels)
depth_no_quiet = remove_quiet_zone(depth_map, quiet_pixels)

intensity_grid = extract_from_module_grid(intensity_no_quiet, module_size)
depth_grid = extract_from_module_grid(depth_no_quiet, module_size)

print(f"Grid size: {intensity_grid.shape[0]}x{intensity_grid.shape[1]}")

reserved = set()
h, w = intensity_grid.shape
for i in range(3):
    for j in range(3):
        reserved.add((i, j))
        reserved.add((i, w - 1 - j))
        reserved.add((h - 1 - i, j))
reserved.add((3, 0))
reserved.add((3, 1))
reserved.add((0, 3))
reserved.add((1, 3))

data_positions = []
for i in range(h):
    for j in range(w):
        if (i, j) not in reserved:
            data_positions.append((i, j))

print(f"\nData positions count: {len(data_positions)}")
print(f"First {min(total_modules_needed, 10)} data positions:")
for idx, (i, j) in enumerate(data_positions[:min(total_modules_needed, 10)]):
    depth_val = int(depth_grid[i, j])
    level = int((depth_val / 255.0) * (stereo_gen.depth_levels - 1) + 0.5)
    bits = format(level, f'0{bits_per_module}b')
    print(f"  Position ({i},{j}): depth={depth_val} -> level={level} -> bits={bits}")

print(f"\n" + "=" * 60)
print("Step 3: Compare expected vs actual")
print("=" * 60)

print(f"\nExpected depth_values: {depth_values}")

actual_depth_values = []
for idx, (i, j) in enumerate(data_positions[:total_modules_needed]):
    depth_val = int(depth_grid[i, j])
    level = int((depth_val / 255.0) * (stereo_gen.depth_levels - 1) + 0.5)
    actual_depth_values.append(level)

print(f"Actual depth_values:   {actual_depth_values}")

match = depth_values == actual_depth_values
print(f"\nMatch: {match}")

if not match:
    print(f"\nMismatch details:")
    for idx in range(min(len(depth_values), len(actual_depth_values))):
        if depth_values[idx] != actual_depth_values[idx]:
            print(f"  Module {idx}: expected={depth_values[idx]}, actual={actual_depth_values[idx]}")

print(f"\n" + "=" * 60)
print("Step 4: Full recognition test")
print("=" * 60)

stereo_rec = StereoscopicRecognizer()
result = stereo_rec.recognize_stereoscopic_3d(intensity_map, depth_map)

print(f"\nRecognition result:")
print(f"  - Module size: {result['module_size']}")
print(f"  - Depth levels: {result['depth_levels']}")
print(f"  - Finder patterns: {result['finder_patterns']}")
print(f"  - Confidence: {result['confidence']:.2f}")
print(f"  - Binary data length: {len(result['binary_data'])}")

print(f"\nOriginal binary ({len(binary_data)} bits):")
print(f"  {binary_data}")

print(f"\nDecoded binary ({len(result['binary_data'])} bits):")
print(f"  {result['binary_data']}")

if len(binary_data) > 0 and len(result['binary_data']) > 0:
    min_len = min(len(binary_data), len(result['binary_data']))
    match_count = sum(1 for a, b in zip(binary_data[:min_len], result['binary_data'][:min_len]) if a == b)
    print(f"\nFirst {min_len} bits match: {match_count}/{min_len} ({match_count*100/min_len:.1f}%)")

decoded = result['decoded_data'].rstrip('\x00')
print(f"\nOriginal: '{test_data}'")
print(f"Decoded:  '{decoded}'")
print(f"Match: {decoded == test_data}")
