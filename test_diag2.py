import sys
sys.path.insert(0, '.')
import numpy as np

from generator.planar_barcode import Planar3DBarcode

test_data = 'Hello 3D Barcode!'

generator = Planar3DBarcode()
barcode = generator.encode_gray_3d(test_data)
print(f"Barcode shape: {barcode.shape}")

finder_pattern = generator._create_finder_pattern()
print(f"\nFinder pattern:")
print(finder_pattern)

print(f"\nActual top-left corner of barcode (first 30x30 pixels):")
print(barcode[:30, :30])

print(f"\nChecking module 10:")
print(f"  First module (0:10, 0:10) mean: {np.mean(barcode[:10, :10])}")
print(f"  Second module (0:10, 10:20) mean: {np.mean(barcode[:10, 10:20])}")
print(f"  Third module (0:10, 20:30) mean: {np.mean(barcode[:10, 20:30])}")

print(f"\nChecking quiet zone (first 40 pixels):")
print(f"  Quiet zone (0:40, 0:40) should be 255 (white)")
print(f"  Actual values at corners:")
print(f"    (0,0) = {barcode[0,0]}")
print(f"    (5,5) = {barcode[5,5]}")
print(f"    (39,39) = {barcode[39,39]}")
print(f"    (40,40) = {barcode[40,40]}")

print(f"\nGrid at (40:120, 40:120) - inner 80x80:")
inner = barcode[40:120, 40:120]
print(f"  Inner shape: {inner.shape}")
print(f"  First 3 modules (0:30, 0:30):")
print(f"    (0:10, 0:10) mean: {np.mean(inner[:10, :10])}")
print(f"    (0:10, 10:20) mean: {np.mean(inner[:10, 10:20])}")
print(f"    (0:10, 20:30) mean: {np.mean(inner[:10, 20:30])}")
print(f"    (10:20, 0:10) mean: {np.mean(inner[10:20, :10])}")
print(f"    (10:20, 10:20) mean: {np.mean(inner[10:20, 10:20])}")
print(f"    (10:20, 20:30) mean: {np.mean(inner[10:20, 20:30])}")
print(f"    (20:30, 0:10) mean: {np.mean(inner[20:30, :10])}")
print(f"    (20:30, 10:20) mean: {np.mean(inner[20:30, 10:20])}")
print(f"    (20:30, 20:30) mean: {np.mean(inner[20:30, 20:30])}")
