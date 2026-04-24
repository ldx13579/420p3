import sys
import os
import numpy as np

print("=" * 60)
print("Test: Detailed Batch Generation & Recognition")
print("=" * 60)

from generator.planar_barcode import Planar3DBarcode
from batch_processor import BatchGenerator, BatchRecognizer

test_data_list = [
    "Batch Item 001",
    "Batch Item 002",
    "Batch Item 003",
]

output_dir = os.path.abspath('test_batch_temp')
print(f"Output directory: {output_dir}")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("\n" + "-" * 60)
print("Test 1: Test individual generation")
print("-" * 60)

generator = Planar3DBarcode()
test_data = "Test Data 123"
barcode = generator.encode_gray_3d(test_data)
print(f"Generated barcode shape: {barcode.shape}")

from recognition.planar_recognizer import PlanarRecognizer
recognizer = PlanarRecognizer()
result = recognizer.recognize_gray_3d(barcode)
print(f"Recognition result: {result}")
if result:
    decoded = result.get('decoded_data', '')
    print(f"Decoded data (repr): {repr(decoded)}")
    stripped = decoded.rstrip('\x00') if decoded else ''
    print(f"Stripped data (repr): {repr(stripped)}")

print("\n" + "-" * 60)
print("Test 2: Test batch generation with details")
print("-" * 60)

batch_gen = BatchGenerator(error_correction=False)
generated = batch_gen.generate_batch(
    test_data_list,
    output_dir,
    barcode_type='gray',
    prefix='test_barcode'
)

print(f"\nGenerated count: {len(generated)}")
for i, item in enumerate(generated):
    print(f"\nItem {i}:")
    print(f"  index: {item.get('index')}")
    print(f"  file_name: {item.get('file_name')}")
    print(f"  original_data: {item.get('original_data')}")
    print(f"  success: {item.get('success')}")

print(f"\nFiles in directory: {os.listdir(output_dir)}")

print("\n" + "-" * 60)
print("Test 3: Test batch recognition with details")
print("-" * 60)

batch_rec = BatchRecognizer(auto_correct=True, error_correction=False)
results = batch_rec.scan_directory(output_dir, recursive=False, barcode_type='auto')

print(f"\nRecognition results:")
for i, result in enumerate(results):
    print(f"\nResult {i}:")
    print(f"  success: {result.get('success')}")
    print(f"  file_name: {result.get('file_name')}")
    decoded = result.get('decoded_data', '')
    print(f"  decoded_data (repr): {repr(decoded)}")
    print(f"  error: {result.get('error')}")

import shutil
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
    print(f"\n[Cleanup] Removed test directory")

print("\n" + "=" * 60)
print("Test Complete")
print("=" * 60)
