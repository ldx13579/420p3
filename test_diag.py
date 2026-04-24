import sys
sys.path.insert(0, '.')

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from utils import text_to_binary, binary_to_text

test_data = 'Hello 3D Barcode!'
print(f"Test data: {repr(test_data)}")

print("\nTest 1: Fresh generator and recognizer")
generator1 = Planar3DBarcode()
barcode1 = generator1.encode_gray_3d(test_data)
print(f"  Gray barcode shape: {barcode1.shape}")

recognizer1 = PlanarRecognizer()
result1 = recognizer1.recognize_gray_3d(barcode1)
print(f"  Module size: {result1['module_size']}")
decoded1 = result1['decoded_data'].rstrip('\x00')
print(f"  Decoded: {repr(decoded1)}")
print(f"  Match: {decoded1 == test_data}")

print("\nTest 2: Reuse generator, new recognizer")
barcode2 = generator1.encode_gray_3d(test_data)
print(f"  Gray barcode shape: {barcode2.shape}")

recognizer2 = PlanarRecognizer()
result2 = recognizer2.recognize_gray_3d(barcode2)
print(f"  Module size: {result2['module_size']}")
decoded2 = result2['decoded_data'].rstrip('\x00')
print(f"  Decoded: {repr(decoded2)}")
print(f"  Match: {decoded2 == test_data}")

print("\nTest 3: Color barcode")
color_barcode = generator1.encode_color_3d(test_data)
print(f"  Color barcode shape: {color_barcode.shape}")

result3 = recognizer2.recognize_color_3d(color_barcode)
print(f"  Module size: {result3['module_size']}")
decoded3 = result3['decoded_data'].rstrip('\x00')
print(f"  Decoded: {repr(decoded3)}")
print(f"  Match: {decoded3 == test_data}")
