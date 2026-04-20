import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.stereoscopic_barcode import Stereoscopic3DBarcode
from recognition.stereoscopic_recognizer import StereoscopicRecognizer
from utils import text_to_binary, binary_to_text, remove_quiet_zone, extract_from_module_grid

test_data = 'Hello 3D Barcode!'

print("=" * 60)
print("Stereoscopic 3D Barcode - Detailed Diagnosis")
print("=" * 60)

stereo_gen = Stereoscopic3DBarcode()
stereo_rec = StereoscopicRecognizer()

intensity_map, depth_map, point_cloud = stereo_gen.encode_stereoscopic_3d(test_data, add_noise=False)
print(f"\nGenerated (no noise):")
print(f"  - Intensity shape: {intensity_map.shape}")
print(f"  - Depth shape: {depth_map.shape}")
print(f"  - Point cloud shape: {point_cloud.shape}")

print("\n" + "=" * 60)
print("Step 1: Check grid before scaling (generator internal grid)")
print("=" * 60)

binary_data = text_to_binary(test_data)
bits_per_module = int(np.log2(stereo_gen.depth_levels))
total_modules_needed = (len(binary_data) + bits_per_module - 1) // bits_per_module
print(f"  - Binary data length: {len(binary_data)} bits")
print(f"  - Bits per module: {bits_per_module}")
print(f"  - Modules needed: {total_modules_needed}")

module_size = stereo_gen.module_size
quiet_zone = stereo_gen.quiet_zone
quiet_pixels = quiet_zone * module_size

print(f"  - Module size: {module_size}")
print(f"  - Quiet zone: {quiet_zone} modules = {quiet_pixels} pixels")

intensity_no_quiet = remove_quiet_zone(intensity_map, quiet_pixels)
depth_no_quiet = remove_quiet_zone(depth_map, quiet_pixels)

print(f"\n  - Intensity without quiet zone: {intensity_no_quiet.shape}")
print(f"  - Depth without quiet zone: {depth_no_quiet.shape}")

grid_h = intensity_no_quiet.shape[0] // module_size
grid_w = intensity_no_quiet.shape[1] // module_size
print(f"  - Grid size: {grid_h}x{grid_w}")

intensity_grid = extract_from_module_grid(intensity_no_quiet, module_size)
depth_grid = extract_from_module_grid(depth_no_quiet, module_size)

print(f"\nIntensity grid (full):")
for i in range(intensity_grid.shape[0]):
    row_str = "  "
    for j in range(intensity_grid.shape[1]):
        row_str += f"{int(intensity_grid[i,j]):4d} "
    print(row_str)

print(f"\nDepth grid (full):")
for i in range(depth_grid.shape[0]):
    row_str = "  "
    for j in range(depth_grid.shape[1]):
        row_str += f"{int(depth_grid[i,j]):4d} "
    print(row_str)

print("\n" + "=" * 60)
print("Step 2: Check finder patterns")
print("=" * 60)

expected_int_pattern = np.array([
    [255, 64, 255],
    [64, 128, 64],
    [255, 64, 255]
], dtype=np.uint8)

expected_depth_pattern = np.array([
    [255, 64, 255],
    [64, 192, 64],
    [255, 64, 255]
], dtype=np.uint8)

print(f"\nExpected intensity finder pattern:")
for i in range(3):
    print(f"  {expected_int_pattern[i]}")

print(f"\nTop-left 3x3 (should be finder pattern):")
print(f"  Intensity:\n{intensity_grid[:3, :3]}")
print(f"  Depth:\n{depth_grid[:3, :3]}")

int_similarity = np.mean(np.abs(intensity_grid[:3, :3].astype(np.int16) - expected_int_pattern.astype(np.int16)))
depth_similarity = np.mean(np.abs(depth_grid[:3, :3].astype(np.int16) - expected_depth_pattern.astype(np.int16)))
combined_similarity = 0.6 * int_similarity + 0.4 * depth_similarity

print(f"\n  Intensity similarity: {int_similarity:.2f}")
print(f"  Depth similarity: {depth_similarity:.2f}")
print(f"  Combined similarity: {combined_similarity:.2f} (threshold: 60)")
print(f"  Should be detected: {combined_similarity < 60}")

print("\n" + "=" * 60)
print("Step 3: Check format info")
print("=" * 60)

depth_levels = 16
level_idx = int(np.log2(depth_levels)) - 1
format_value = level_idx * 32

print(f"\nExpected format:")
print(f"  depth_levels = {depth_levels}")
print(f"  level_idx = log2({depth_levels}) - 1 = {level_idx}")
print(f"  format_value = {level_idx} * 32 = {format_value}")
print(f"  Expected intensity format: [{format_value}, 255, {format_value}, 255]")

print(f"\nExtracted format info:")
print(f"  Position (3,0): intensity={int(intensity_grid[3,0])}, depth={int(depth_grid[3,0])}")
print(f"  Position (3,1): intensity={int(intensity_grid[3,1])}, depth={int(depth_grid[3,1])}")
print(f"  Position (0,3): intensity={int(intensity_grid[0,3])}, depth={int(depth_grid[0,3])}")
print(f"  Position (1,3): intensity={int(intensity_grid[1,3])}, depth={int(depth_grid[1,3])}")

detected_level_idx = int(intensity_grid[3, 0]) // 32
detected_depth_levels = 2 ** (detected_level_idx + 1)

print(f"\n  Detected level_idx = {int(intensity_grid[3,0])} // 32 = {detected_level_idx}")
print(f"  Detected depth_levels = 2^({detected_level_idx}+1) = {detected_depth_levels}")

print("\n" + "=" * 60)
print("Step 4: Check data module positions")
print("=" * 60)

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

print(f"\nTotal positions: {h * w}")
print(f"Reserved positions: {len(reserved)}")
print(f"Data positions: {len(data_positions)}")
print(f"Modules needed: {total_modules_needed}")
print(f"Enough positions: {len(data_positions) >= total_modules_needed}")

print(f"\nFirst 10 data positions with values:")
for idx, (i, j) in enumerate(data_positions[:10]):
    int_val = int(intensity_grid[i, j])
    depth_val = int(depth_grid[i, j])
    print(f"  {idx}: ({i},{j}) -> intensity={int_val}, depth={depth_val}")

print("\n" + "=" * 60)
print("Step 5: Full recognition test (no noise)")
print("=" * 60)

result = stereo_rec.recognize_stereoscopic_3d(intensity_map, depth_map)

print(f"\nRecognition result:")
print(f"  - Module size: {result['module_size']}")
print(f"  - Depth levels: {result['depth_levels']}")
print(f"  - Confidence: {result['confidence']:.2f}")
print(f"  - Finder patterns: {result['finder_patterns']}")
print(f"  - Binary data length: {len(result['binary_data'])}")

decoded = result['decoded_data'].rstrip('\x00')
print(f"\nOriginal data: '{test_data}'")
print(f"Decoded data: '{decoded}'")
print(f"Match: {decoded == test_data}")

if decoded != test_data:
    print(f"\nOriginal binary ({len(binary_data)} bits):")
    print(f"  {binary_data}")
    print(f"\nDecoded binary ({len(result['binary_data'])} bits):")
    print(f"  {result['binary_data']}")
