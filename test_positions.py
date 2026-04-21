import sys
sys.path.insert(0, '.')
import numpy as np

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer

print("=" * 60)
print("Test: Data Module Positions")
print("=" * 60)

generator = Planar3DBarcode()
recognizer = PlanarRecognizer()

grid_size = 8

gen_positions = generator._data_module_positions(grid_size, grid_size)
print(f"Generator positions count: {len(gen_positions)}")
print(f"Generator positions: {gen_positions}")

dummy_grid = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
rec_modules = recognizer._extract_color_data_modules(dummy_grid, 8, 4, 4)

rec_positions = []
reserved = set()
for i in range(3):
    for j in range(3):
        reserved.add((i, j))
        reserved.add((i, grid_size - 1 - j))
        reserved.add((grid_size - 1 - i, j))

reserved.add((3, 0))
reserved.add((3, 1))
reserved.add((0, 3))
reserved.add((1, 3))

mid_row, mid_col = grid_size // 2 - 1, grid_size // 2 - 1
if mid_row > 3 and mid_col > 3:
    for i in range(3):
        for j in range(3):
            reserved.add((mid_row + i, mid_col + j))

for i in range(grid_size):
    for j in range(grid_size):
        if (i, j) not in reserved:
            rec_positions.append((i, j))

print(f"\nRecognizer positions count: {len(rec_positions)}")
print(f"Recognizer positions: {rec_positions}")

print(f"\nPositions match: {gen_positions == rec_positions}")

if gen_positions != rec_positions:
    print("\nDifferences:")
    for i, (g, r) in enumerate(zip(gen_positions, rec_positions)):
        if g != r:
            print(f"  Index {i}: Generator {g} vs Recognizer {r}")

print("\n" + "=" * 60)
print("Reserved positions:")
print("=" * 60)
print(sorted(reserved))
