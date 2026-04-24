import sys
sys.path.insert(0, '.')

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from utils import text_to_binary, binary_to_text

test_data = 'Hello 3D Barcode!'
print(f'Test data: {test_data}')
print(f'Original binary: {text_to_binary(test_data)[:100]}...')

generator = Planar3DBarcode()
barcode = generator.encode_gray_3d(test_data)
print(f'Barcode shape: {barcode.shape}')

recognizer = PlanarRecognizer()

print()
print('=== Debug Recognition ===')

if len(barcode.shape) == 3:
    gray = recognizer._rgb_to_gray(barcode)
else:
    gray = barcode.copy()

print(f'Gray shape: {gray.shape}')

module_size = recognizer._estimate_module_size(gray)
print(f'Estimated module size: {module_size}')

grid = recognizer._extract_grid(gray, module_size)
print(f'Extracted grid shape: {grid.shape}')
print(f'Grid sample (top-left 8x8):')
print(grid[:8, :8])

data_modules = recognizer._extract_data_modules(grid, 16)
print(f'Number of data modules: {len(data_modules)}')
print(f'First 20 data module values: {data_modules[:20]}')

binary_data = recognizer._gray_to_binary(data_modules, 16)
print(f'Binary data length: {len(binary_data)}')
print(f'First 100 bits: {binary_data[:100]}')

decoded_text = binary_to_text(binary_data)
print(f'Decoded text: "{decoded_text}"')

original_binary = text_to_binary(test_data)
print()
print(f'Original binary length: {len(original_binary)}')
print(f'Generated binary length: {len(binary_data)}')

min_len = min(len(original_binary), len(binary_data))
if min_len > 0:
    correct_bits = sum(1 for i in range(min_len) if original_binary[i] == binary_data[i])
    accuracy = correct_bits / min_len * 100
    print(f'Bit accuracy in first {min_len} bits: {accuracy:.1f}%')
