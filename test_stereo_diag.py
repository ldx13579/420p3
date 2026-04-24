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

intensity_map, depth_map, point_cloud = stereo_gen.encode_stereoscopic_3d(test_data)
print(f"\nGenerated:")
print(f"  - Intensity shape: {intensity_map.shape}")
print(f"  - Depth shape: {depth_map.shape}")
print(f"  - Point cloud shape: {point_cloud.shape}")

print("\n" + "=" * 60)
print("Step 1: Check grid before scaling (generator internal grid)")
print("=" * 60)

binary_data = text_to_binary(test_data)
bits_per_module = int(np.log2(stereo_gen.depth_levels))
total_modules_needed = (len(binary_data) + bits_per_module - 1) // bits_per_module
side_length = int(np.ceil(np.sqrt(total_modules_needed + 8)))
print(f"  - Binary data length: {len(binary_data)} bits")
print(f"  - Bits per module: {bits_per_module}")
print(f"  - Modules needed: {total_modules_needed}")
print(f"  - Grid size: {side_length}x{side_length}")

finder_pattern_int, finder_pattern_depth = stereo_gen._create_3d_finder_pattern()
print(f"\nExpected finder pattern (intensity):")
print(finder_pattern_int)
print(f"\nExpected finder pattern (depth):")
print(finder_pattern_depth)

format_int, format_depth = stereo_gen._encode_3d_format_info(stereo_gen.depth_levels)
print(f"\nFormat info (intensity): {format_int}")
print(f"Format info (depth): {format_depth}")

print("\n" + "=" * 60)
print("Step 2: Extract grid from generated images")
print("=" * 60)

module_size = stereo_gen.module_size
quiet_zone = stereo_gen.quiet_zone
quiet_pixels = quiet_zone * module_size

print(f"  - Module size: {module_size}")
print(f"  - Quiet zone: {quiet_zone} modules = {quiet_pixels} pixels")

intensity_no_quiet = remove_quiet_zone(intensity_map, quiet_pixels)
depth_no_quiet = remove_quiet_zone(depth_map, quiet_pixels)

print(f"\n  - Intensity without quiet zone: {intensity_no_quiet.shape}")
print(f"  - Depth without quiet zone: {depth_no_quiet.shape}")

intensity_grid = extract_from_module_grid(intensity_no_quiet, module_size)
depth_grid = extract_from_module_grid(depth_no_quiet, module_size)

print(f"\n  - Extracted intensity grid shape: {intensity_grid.shape}")
print(f"  - Extracted depth grid shape: {depth_grid.shape}")

print("\nIntensity grid (top-left 8x8):")
for i in range(min(8, intensity_grid.shape[0])):
    row_str = "  "
    for j in range(min(8, intensity_grid.shape[1])):
        row_str += f"{int(intensity_grid[i,j]):4d} "
    print(row_str)

print("\nDepth grid (top-left 8x8):")
for i in range(min(8, depth_grid.shape[0])):
    row_str = "  "
    for j in range(min(8, depth_grid.shape[1])):
        row_str += f"{int(depth_grid[i,j]):4d} "
    print(row_str)

print("\n" + "=" * 60)
print("Step 3: Check finder patterns in extracted grid")
print("=" * 60)

print("\nTop-left 3x3 (should be finder pattern):")
print(f"  Intensity:\n{intensity_grid[:3, :3]}")
print(f"  Depth:\n{depth_grid[:3, :3]}")

top_left_int_match = np.allclose(intensity_grid[:3, :3], finder_pattern_int, atol=10)
top_left_depth_match = np.allclose(depth_grid[:3, :3], finder_pattern_depth, atol=10)
print(f"\n  Intensity match: {top_left_int_match}")
print(f"  Depth match: {top_left_depth_match}")

print("\n" + "=" * 60)
print("Step 4: Check format info in extracted grid")
print("=" * 60)

print(f"\nPosition (3,0) and (3,1) (format info row):")
print(f"  Intensity at (3,0): {int(intensity_grid[3,0])}, (3,1): {int(intensity_grid[3,1])}")
print(f"  Depth at (3,0): {int(depth_grid[3,0])}, (3,1): {int(depth_grid[3,1])}")

print(f"\nPosition (0,3) and (1,3) (format info column):")
print(f"  Intensity at (0,3): {int(intensity_grid[0,3])}, (1,3): {int(intensity_grid[1,3])}")
print(f"  Depth at (0,3): {int(depth_grid[0,3])}, (1,3): {int(depth_grid[1,3])}")

print(f"\nExpected format intensity: {format_int}, depth: {format_depth}")

print("\n" + "=" * 60)
print("Step 5: Full recognition debug")
print("=" * 60)

result = stereo_rec.recognize_stereoscopic_3d(intensity_map, depth_map)

print(f"\nRecognition result:")
print(f"  - Decoded data: {repr(result['decoded_data'])}")
print(f"  - Binary data length: {len(result['binary_data'])}")
print(f"  - Module size: {result['module_size']}")
print(f"  - Depth levels: {result['depth_levels']}")
print(f"  - Confidence: {result['confidence']:.2f}")
print(f"  - Finder patterns: {result['finder_patterns']}")

print("\n" + "=" * 60)
print("Step 6: Check extracted grids from recognition")
print("=" * 60)

history = result['history']
if 'intensity_grid' in history:
    rec_int_grid = history['intensity_grid']
    rec_depth_grid = history['depth_grid']
    print(f"\nRecognizer extracted intensity grid shape: {rec_int_grid.shape}")
    print(f"Recognizer extracted depth grid shape: {rec_depth_grid.shape}")
    
    print(f"\nRecognizer intensity grid (top-left 8x8):")
    for i in range(min(8, rec_int_grid.shape[0])):
        row_str = "  "
        for j in range(min(8, rec_int_grid.shape[1])):
            row_str += f"{int(rec_int_grid[i,j]):4d} "
        print(row_str)
    
    print(f"\nRecognizer depth grid (top-left 8x8):")
    for i in range(min(8, rec_depth_grid.shape[0])):
        row_str = "  "
        for j in range(min(8, rec_depth_grid.shape[1])):
            row_str += f"{int(rec_depth_grid[i,j]):4d} "
        print(row_str)

print("\n" + "=" * 60)
print("Step 7: Check data modules extraction")
print("=" * 60)

if '3d_data_modules' in history:
    data_modules = history['3d_data_modules']
    print(f"\nData modules count: {len(data_modules)}")
    print(f"First 10 data modules (intensity, depth):")
    for i in range(min(10, len(data_modules))):
        int_val, depth_val = data_modules[i]
        print(f"  {i}: ({int(int_val)}, {int(depth_val)})")

if '3d_format_info' in history:
    format_info = history['3d_format_info']
    print(f"\nFormat info from recognizer: {format_info}")

print("\n" + "=" * 60)
print("Step 8: Compare with original binary data")
print("=" * 60)

print(f"\nOriginal binary data ({len(binary_data)} bits):")
print(f"  {binary_data}")

if 'binary_data' in history:
    rec_binary = history['binary_data']
    print(f"\nRecognizer binary data ({len(rec_binary)} bits):")
    print(f"  {rec_binary}")
    
    if len(binary_data) > 0 and len(rec_binary) > 0:
        min_len = min(len(binary_data), len(rec_binary))
        match_count = sum(1 for a, b in zip(binary_data[:min_len], rec_binary[:min_len]) if a == b)
        print(f"\nFirst {min_len} bits match: {match_count}/{min_len} ({match_count*100/min_len:.1f}%)")
