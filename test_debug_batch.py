import sys
import os
import numpy as np
import cv2

print("=" * 60)
print("Test: Batch Recognition Debug")
print("=" * 60)

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from image_correction import ImageCorrector

test_data = "Batch Item Test 123"
output_dir = os.path.abspath('test_debug')

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("\n" + "-" * 60)
print("Step 1: Generate barcode")
print("-" * 60)

generator = Planar3DBarcode()
barcode = generator.encode_gray_3d(test_data)
print(f"Generated barcode shape: {barcode.shape}")
print(f"Barcode unique values: {np.unique(barcode)[:10]}")

save_path = os.path.join(output_dir, 'debug_test.png')
retval, buffer = cv2.imencode('.png', barcode)
if retval:
    with open(save_path, 'wb') as f:
        f.write(buffer)
print(f"Saved to: {save_path}")

print("\n" + "-" * 60)
print("Step 2: Load using np.fromfile + cv2.imdecode (like BatchRecognizer)")
print("-" * 60)

img_array = np.fromfile(save_path, dtype=np.uint8)
loaded = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
print(f"Loaded shape: {loaded.shape}")

if len(loaded.shape) == 3:
    loaded_rgb = cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)
else:
    loaded_rgb = loaded

print(f"Loaded RGB shape: {loaded_rgb.shape}")
print(f"Loaded RGB unique values: {np.unique(loaded_rgb)[:10]}")

print("\n" + "-" * 60)
print("Step 3: Check if it's really grayscale")
print("-" * 60)

is_color = len(loaded_rgb.shape) == 3 and loaded_rgb.shape[2] == 3
print(f"Initial is_color: {is_color}")

if is_color:
    r, g, b = loaded_rgb[:, :, 0], loaded_rgb[:, :, 1], loaded_rgb[:, :, 2]
    print(f"R unique: {np.unique(r)[:10]}")
    print(f"G unique: {np.unique(g)[:10]}")
    print(f"B unique: {np.unique(b)[:10]}")
    print(f"R == G: {np.all(r == g)}")
    print(f"G == B: {np.all(g == b)}")
    if np.all(r == g) and np.all(g == b):
        is_color = False
        print(f"Updated is_color: {is_color}")

print("\n" + "-" * 60)
print("Step 4: Recognize without conversion")
print("-" * 60)

recognizer = PlanarRecognizer()

print("Recognizing as color (3-channel RGB):")
result_color = recognizer.recognize_color_3d(loaded_rgb)
if result_color:
    print(f"  decoded: {repr(result_color.get('decoded_data', ''))}")
else:
    print(f"  result: {result_color}")

print("\nRecognizing as grayscale (converted to 2D):")
loaded_gray = cv2.cvtColor(loaded_rgb, cv2.COLOR_RGB2GRAY)
print(f"  Gray shape: {loaded_gray.shape}")
print(f"  Gray unique: {np.unique(loaded_gray)[:10]}")

result_gray = recognizer.recognize_gray_3d(loaded_gray)
if result_gray:
    print(f"  decoded: {repr(result_gray.get('decoded_data', ''))}")
else:
    print(f"  result: {result_gray}")

print("\n" + "-" * 60)
print("Step 5: Compare with original barcode recognition")
print("-" * 60)

print("Recognizing original barcode (direct):")
result_orig = recognizer.recognize_gray_3d(barcode)
if result_orig:
    print(f"  decoded: {repr(result_orig.get('decoded_data', ''))}")
else:
    print(f"  result: {result_orig}")

print("\n" + "-" * 60)
print("Step 6: Compare original and loaded_gray")
print("-" * 60)

print(f"Original shape: {barcode.shape}")
print(f"Loaded gray shape: {loaded_gray.shape}")

if barcode.shape == loaded_gray.shape:
    diff = np.abs(barcode.astype(int) - loaded_gray.astype(int))
    print(f"Max difference: {np.max(diff)}")
    print(f"Pixels different: {np.sum(diff > 0)}")
    if np.sum(diff > 0) > 0:
        print(f"Different pixels at: {np.where(diff > 0)}")
else:
    print("Shapes are different!")

print("\n" + "-" * 60)
print("Step 7: Test with auto_correct")
print("-" * 60)

corrector = ImageCorrector()
corrected, correction_result = corrector.auto_correct(loaded_rgb)
print(f"Correction result: {correction_result}")
print(f"Corrected shape: {corrected.shape}")

print("\nRecognizing corrected image:")
if len(corrected.shape) == 3:
    corrected_gray = cv2.cvtColor(corrected, cv2.COLOR_RGB2GRAY)
else:
    corrected_gray = corrected

result_corrected = recognizer.recognize_gray_3d(corrected_gray)
if result_corrected:
    print(f"  decoded: {repr(result_corrected.get('decoded_data', ''))}")
else:
    print(f"  result: {result_corrected}")

import shutil
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
    print(f"\n[Cleanup] Removed test directory")

print("\n" + "=" * 60)
print("Test Complete")
print("=" * 60)
