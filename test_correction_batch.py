import sys
import os
import numpy as np

print("=" * 60)
print("Test Image Correction & Batch Processing")
print("=" * 60)

from generator.planar_barcode import Planar3DBarcode
from image_correction import ImageCorrector, BarcodeLocator

print("\n" + "-" * 60)
print("Test 1: Generate test barcode")
print("-" * 60)

generator = Planar3DBarcode()
test_data = "Test Correction 12345"
barcode = generator.encode_gray_3d(test_data)
print(f"   Barcode shape: {barcode.shape}")

print("\n" + "-" * 60)
print("Test 2: Rotation correction")
print("-" * 60)

import cv2

corrector = ImageCorrector()

test_angle = 15.0
h, w = barcode.shape[:2]
center = (w // 2, h // 2)

M = cv2.getRotationMatrix2D(center, test_angle, 1.0)
cos = np.abs(M[0, 0])
sin = np.abs(M[0, 1])
new_w = int((h * sin) + (w * cos))
new_h = int((h * cos) + (w * sin))
M[0, 2] += (new_w / 2) - center[0]
M[1, 2] += (new_h / 2) - center[1]

rotated = cv2.warpAffine(barcode, M, (new_w, new_h), 
                          flags=cv2.INTER_CUBIC, 
                          borderMode=cv2.BORDER_CONSTANT, 
                          borderValue=255)

print(f"   Applied rotation: {test_angle} degrees")
print(f"   Rotated shape: {rotated.shape}")

estimated_angle = corrector._estimate_rotation_angle(rotated)
print(f"   Estimated rotation: {estimated_angle:.2f} degrees")

corrected, applied_angle = corrector.correct_rotation(rotated)
print(f"   Corrected with angle: {applied_angle:.2f} degrees")
print(f"   Corrected shape: {corrected.shape}")

print("\n" + "-" * 60)
print("Test 3: Corner detection")
print("-" * 60)

corners = corrector._detect_barcode_corners(barcode)
print(f"   Detected corners: {corners}")
print(f"   Number of corners: {len(corners)}")

print("\n" + "-" * 60)
print("Test 4: Auto correction")
print("-" * 60)

auto_corrected, auto_result = corrector.auto_correct(rotated)
print(f"   Auto correction result:")
print(f"   - Rotation corrected: {auto_result['rotation_corrected']}")
print(f"   - Rotation angle: {auto_result['rotation_angle']:.2f}")
print(f"   - Perspective corrected: {auto_result['perspective_corrected']}")

print("\n" + "-" * 60)
print("Test 5: Barcode locator")
print("-" * 60)

locator = BarcodeLocator()

h, w = barcode.shape
large_image = np.ones((h + 100, w + 100), dtype=np.uint8) * 255
large_image[50:50+h, 50:50+w] = barcode

barcodes = locator.find_barcodes(large_image)
print(f"   Found {len(barcodes)} barcode(s)")
for i, bc in enumerate(barcodes):
    print(f"   Barcode {i+1}:")
    print(f"   - Position: ({bc['x']}, {bc['y']})")
    print(f"   - Size: {bc['width']}x{bc['height']}")

print("\n" + "-" * 60)
print("Test 6: Batch generation and recognition")
print("-" * 60)

from batch_processor import BatchGenerator, BatchRecognizer

test_data_list = [
    "Batch Item 001",
    "Batch Item 002",
    "Batch Item 003",
]

output_dir = os.path.abspath('test_batch_temp')
print(f"   Output directory: {output_dir}")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

batch_gen = BatchGenerator(error_correction=False)
generated = batch_gen.generate_batch(
    test_data_list,
    output_dir,
    barcode_type='gray',
    prefix='test_barcode'
)

print(f"\n   Generated {len(generated)} barcodes")
for item in generated:
    print(f"   - {item['file_name']}: {item['original_data']}")

print(f"\n   Files in directory: {os.listdir(output_dir)}")

batch_rec = BatchRecognizer(auto_correct=True)
results = batch_rec.scan_directory(output_dir, recursive=False, barcode_type='auto')

print(f"\n   Recognition results:")
for result in results:
    if result.get('success', False):
        print(f"   - {result['file_name']}: {result['decoded_data']}")
    else:
        print(f"   - {result['file_name']}: FAILED - {result.get('error', 'Unknown error')}")

if batch_rec.results:
    summary = batch_rec.get_summary()
    print(f"\n   Summary:")
    if 'total_images' in summary:
        print(f"   - Total: {summary['total_images']}")
        print(f"   - Successful: {summary['successful']}")
        print(f"   - Failed: {summary['failed']}")
        print(f"   - Success rate: {summary['success_rate']}")
    else:
        print(f"   - {summary.get('message', 'No summary available')}")
else:
    print(f"\n   No results to summarize")

import shutil
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
    print(f"\n[Cleanup] Removed test directory: {output_dir}")

print("\n" + "=" * 60)
print("IMAGE CORRECTION & BATCH PROCESSING TESTS COMPLETED!")
print("=" * 60)
