import sys
import os
sys.path.insert(0, '.')

import numpy as np

print("=" * 60)
print("Test New Features: Error Correction, Image Correction, Batch Processing")
print("=" * 60)

print("\n" + "-" * 60)
print("Test 1: Reed-Solomon Error Correction")
print("-" * 60)

from error_correction import ReedSolomon, ErrorCorrection, binary_to_bytes, bytes_to_binary

print("\n1.1 Test RS encoding...")
rs = ReedSolomon(nsym=10)
data = [65, 66, 67, 68, 69]
encoded = rs.encode(data)
print(f"   Original data: {data}")
print(f"   Encoded data: {encoded}")
print(f"   Length: {len(encoded)} (data: {len(data)}, ecc: {len(encoded) - len(data)})")

print("\n1.2 Test RS decoding without errors...")
decoded, errors = rs.decode(encoded)
print(f"   Decoded: {decoded}")
print(f"   Errors corrected: {errors}")
print(f"   Match: {list(decoded) == data}")

print("\n1.3 Test RS decoding with errors...")
corrupted = encoded.copy()
corrupted[2] = 100
corrupted[5] = 200
print(f"   Corrupted: {corrupted}")

decoded, errors = rs.decode(corrupted)
print(f"   Decoded: {decoded}")
print(f"   Errors corrected: {errors}")
print(f"   Match: {list(decoded) == data}")

print("\n1.4 Test ErrorCorrection class...")
ec = ErrorCorrection(ec_level='M')
original_data = b"Hello, 3D Barcode!"
encoded_data = ec.encode(original_data)
print(f"   Original: {original_data}")
print(f"   Encoded length: {len(encoded_data)}")

corrupted_encoded = list(encoded_data)
corrupted_encoded[3] = 0xFF
corrupted_encoded[7] = 0x00
corrupted_encoded[10] = 0xAA

decoded_data, num_errors = ec.decode(bytes(corrupted_encoded))
print(f"   Decoded: {decoded_data}")
print(f"   Errors corrected: {num_errors}")
print(f"   Match: {decoded_data == original_data}")

print("\n" + "-" * 60)
print("Test 2: Image Correction (Rotation & Perspective)")
print("-" * 60)

from image_correction import ImageCorrector, BarcodeLocator
from generator.planar_barcode import Planar3DBarcode

print("\n2.1 Generate test barcode...")
generator = Planar3DBarcode()
test_data = "Test Correction 12345"
barcode = generator.encode_gray_3d(test_data)
print(f"   Barcode shape: {barcode.shape}")

print("\n2.2 Test rotation estimation...")
corrector = ImageCorrector()

test_angle = 15.0
h, w = barcode.shape[:2]
center = (w // 2, h // 2)

import cv2
M = cv2.getRotationMatrix2D(center, test_angle, 1.0)
rotated = cv2.warpAffine(barcode, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

estimated_angle = corrector._estimate_rotation_angle(rotated)
print(f"   Test rotation: {test_angle} degrees")
print(f"   Estimated rotation: {estimated_angle:.2f} degrees")
print(f"   Error: {abs(estimated_angle - test_angle):.2f} degrees")

print("\n2.3 Test rotation correction...")
corrected, applied_angle = corrector.correct_rotation(rotated)
print(f"   Corrected with angle: {applied_angle:.2f} degrees")
print(f"   Corrected shape: {corrected.shape}")

print("\n2.4 Test corner detection...")
corners = corrector._detect_barcode_corners(barcode)
print(f"   Detected corners: {corners}")
print(f"   Number of corners: {len(corners)}")

print("\n2.5 Test perspective correction...")
h, w = barcode.shape[:2]
src_points = np.float32([
    [0, 0],
    [w-1, 0],
    [w-1, h-1],
    [0, h-1]
])

offset = 20
dst_points = np.float32([
    [offset, 0],
    [w-1-offset, offset],
    [w-1, h-1-offset],
    [0, h-1]
])

perspective_M = cv2.getPerspectiveTransform(src_points, dst_points)
perspective_distorted = cv2.warpPerspective(
    barcode, perspective_M, (w, h),
    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255
)

corrected_perspective, result = corrector.correct_perspective(perspective_distorted)
print(f"   Perspective correction status: {result['status']}")
if result['status'] == 'success':
    print(f"   Detected corners: {result.get('corners', 'N/A')}")

print("\n2.6 Test auto correction...")
auto_corrected, auto_result = corrector.auto_correct(rotated)
print(f"   Auto correction result:")
print(f"   - Rotation corrected: {auto_result['rotation_corrected']}")
print(f"   - Rotation angle: {auto_result['rotation_angle']:.2f}")
print(f"   - Perspective corrected: {auto_result['perspective_corrected']}")

print("\n" + "-" * 60)
print("Test 3: Batch Processor")
print("-" * 60)

from batch_processor import BatchGenerator, BatchRecognizer

print("\n3.1 Test batch generation...")
test_data_list = [
    "Batch Item 001",
    "Batch Item 002",
    "Batch Item 003",
    "Batch Item 004",
    "Batch Item 005",
]

output_dir = os.path.join(os.path.dirname(__file__), 'test_batch_output')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

batch_gen = BatchGenerator(error_correction=True, ec_level='M')
generated = batch_gen.generate_batch(
    test_data_list,
    output_dir,
    barcode_type='gray',
    prefix='test_barcode'
)

print(f"   Generated {len(generated)} barcodes")
for item in generated:
    print(f"   - {item['file_name']}: {item['original_data']}")

manifest_path = os.path.join(output_dir, 'manifest.json')
batch_gen.export_manifest(manifest_path)

print("\n3.2 Test batch recognition...")
batch_rec = BatchRecognizer(error_correction=True, auto_correct=True)
results = batch_rec.scan_directory(output_dir, recursive=False, barcode_type='auto')

print(f"\n   Recognition results:")
for result in results:
    if result.get('success', False):
        print(f"   - {result['file_name']}: {result['decoded_data']}")
    else:
        print(f"   - {result['file_name']}: FAILED - {result.get('error', 'Unknown error')}")

summary = batch_rec.get_summary()
print(f"\n   Summary:")
print(f"   - Total: {summary['total_images']}")
print(f"   - Successful: {summary['successful']}")
print(f"   - Failed: {summary['failed']}")
print(f"   - Success rate: {summary['success_rate']}")

print("\n3.3 Test export functions...")
json_path = os.path.join(output_dir, 'results.json')
csv_path = os.path.join(output_dir, 'results.csv')

batch_rec.export_to_json(json_path)
batch_rec.export_to_csv(csv_path)

print(f"\n   Exported:")
print(f"   - JSON: {json_path}")
print(f"   - CSV: {csv_path}")

print("\n" + "=" * 60)
print("ALL NEW FEATURES TESTED!")
print("=" * 60)

print("\nSummary of new features:")
print("  1. Error Correction: Reed-Solomon codes (L/M/Q/H levels)")
print("  2. Image Correction: Rotation detection + Perspective warp")
print("  3. Batch Processing: Generate/Recognize multiple barcodes")
print("  4. Export: JSON and CSV output formats")

import shutil
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
    print(f"\n[Cleanup] Removed test directory: {output_dir}")
