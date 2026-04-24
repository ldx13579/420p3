import sys
import os
import numpy as np
import cv2

print("=" * 60)
print("Test: Image Save/Load Verification")
print("=" * 60)

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer

test_data = "Test Verification 123"
output_dir = os.path.abspath('test_verification')

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("\n" + "-" * 60)
print("Step 1: Generate barcode")
print("-" * 60)

generator = Planar3DBarcode()
barcode = generator.encode_gray_3d(test_data)
print(f"Generated barcode shape: {barcode.shape}")
print(f"Barcode dtype: {barcode.dtype}")
print(f"Barcode unique values: {np.unique(barcode)[:10]}")

print("\n" + "-" * 60)
print("Step 2: Recognize directly (no save/load)")
print("-" * 60)

recognizer = PlanarRecognizer()
result = recognizer.recognize_gray_3d(barcode)
if result:
    decoded = result.get('decoded_data', '')
    print(f"Direct recognition - decoded: {repr(decoded)}")
    print(f"Direct recognition - success: {decoded.rstrip(chr(0)) == test_data}")

print("\n" + "-" * 60)
print("Step 3: Save using cv2.imencode (like BatchGenerator)")
print("-" * 60)

save_path = os.path.join(output_dir, 'test_1.png')
retval, buffer = cv2.imencode('.png', barcode)
print(f"imencode retval: {retval}")
print(f"Buffer size: {len(buffer)}")

if retval:
    with open(save_path, 'wb') as f:
        f.write(buffer)
    print(f"Saved to: {save_path}")
    print(f"File exists: {os.path.exists(save_path)}")
    print(f"File size: {os.path.getsize(save_path)}")

print("\n" + "-" * 60)
print("Step 4: Load using np.fromfile + cv2.imdecode (like BatchRecognizer)")
print("-" * 60)

img_array = np.fromfile(save_path, dtype=np.uint8)
print(f"fromfile array shape: {img_array.shape}")

loaded = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
print(f"imdecode (COLOR) shape: {loaded.shape}")
print(f"imdecode (COLOR) dtype: {loaded.dtype}")

if len(loaded.shape) == 3:
    loaded_gray = cv2.cvtColor(loaded, cv2.COLOR_BGR2GRAY)
else:
    loaded_gray = loaded

print(f"Loaded gray unique values: {np.unique(loaded_gray)[:10]}")

print("\n" + "-" * 60)
print("Step 5: Recognize loaded image")
print("-" * 60)

result2 = recognizer.recognize_gray_3d(loaded_gray)
if result2:
    decoded2 = result2.get('decoded_data', '')
    print(f"Loaded recognition - decoded: {repr(decoded2)}")
    print(f"Loaded recognition - success: {decoded2.rstrip(chr(0)) == test_data}")

print("\n" + "-" * 60)
print("Step 6: Compare original and loaded")
print("-" * 60)

print(f"Original shape: {barcode.shape}")
print(f"Loaded gray shape: {loaded_gray.shape}")

if barcode.shape == loaded_gray.shape:
    diff = np.abs(barcode.astype(int) - loaded_gray.astype(int))
    print(f"Max difference: {np.max(diff)}")
    print(f"Pixels different: {np.sum(diff > 0)}")
else:
    print("Shapes are different!")

import shutil
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
    print(f"\n[Cleanup] Removed test directory")

print("\n" + "=" * 60)
print("Test Complete")
print("=" * 60)
