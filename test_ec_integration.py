import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("Test: RS Error Correction Integration")
print("=" * 60)

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer

test_data = "Hello 3D Barcode with Error Correction!"

print(f"\nTest data: {test_data}")
print(f"Data length: {len(test_data)}")

print("\n" + "-" * 60)
print("Test 1: Generate barcode WITH error correction enabled")
print("-" * 60)

generator_ec = Planar3DBarcode(error_correction=True, ec_level='M')
barcode_ec = generator_ec.encode_gray_3d(test_data)
print(f"Barcode shape: {barcode_ec.shape}")
print(f"Error correction enabled: {generator_ec.error_correction_enabled}")
print(f"EC level: {generator_ec.ec_level}")

print("\n" + "-" * 60)
print("Test 2: Generate barcode WITHOUT error correction")
print("-" * 60)

generator_no_ec = Planar3DBarcode(error_correction=False)
barcode_no_ec = generator_no_ec.encode_gray_3d(test_data)
print(f"Barcode shape: {barcode_no_ec.shape}")
print(f"Error correction enabled: {generator_no_ec.error_correction_enabled}")

print("\n" + "-" * 60)
print("Test 3: Recognize barcode WITH error correction")
print("-" * 60)

recognizer = PlanarRecognizer(error_correction=True)
result_ec = recognizer.recognize_gray_3d(barcode_ec)

print(f"Decoded data: {repr(result_ec.get('decoded_data', ''))}")
print(f"Error correction enabled in barcode: {result_ec.get('error_correction_enabled')}")
print(f"Error correction level: {result_ec.get('error_correction_level')}")
print(f"Corrections applied: {result_ec.get('corrections_applied', 0)}")

decoded = result_ec.get('decoded_data', '').rstrip('\x00')
expected = test_data.rstrip('\x00')
print(f"\nMatch: {decoded == expected}")
if decoded != expected:
    print(f"  Expected: {repr(expected)}")
    print(f"  Got:      {repr(decoded)}")

print("\n" + "-" * 60)
print("Test 4: Recognize barcode WITHOUT error correction")
print("-" * 60)

result_no_ec = recognizer.recognize_gray_3d(barcode_no_ec)

print(f"Decoded data: {repr(result_no_ec.get('decoded_data', ''))}")
print(f"Error correction enabled in barcode: {result_no_ec.get('error_correction_enabled')}")
print(f"Error correction level: {result_no_ec.get('error_correction_level')}")
print(f"Corrections applied: {result_no_ec.get('corrections_applied', 0)}")

decoded_no_ec = result_no_ec.get('decoded_data', '').rstrip('\x00')
print(f"\nMatch: {decoded_no_ec == expected}")

print("\n" + "-" * 60)
print("Test 5: Color barcode with error correction")
print("-" * 60)

test_data_color = "Color Barcode EC Test"
generator_color = Planar3DBarcode(error_correction=True, ec_level='Q')
barcode_color = generator_color.encode_color_3d(test_data_color)
print(f"Color barcode shape: {barcode_color.shape}")

result_color = recognizer.recognize_color_3d(barcode_color)
print(f"Decoded data: {repr(result_color.get('decoded_data', ''))}")
print(f"Error correction enabled: {result_color.get('error_correction_enabled')}")
print(f"Error correction level: {result_color.get('error_correction_level')}")

decoded_color = result_color.get('decoded_data', '').rstrip('\x00')
expected_color = test_data_color.rstrip('\x00')
print(f"\nMatch: {decoded_color == expected_color}")

print("\n" + "=" * 60)
print("RS Error Correction Integration Test Complete!")
print("=" * 60)
