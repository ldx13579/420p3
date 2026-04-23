import sys
import os
import numpy as np

print("=" * 60)
print("Test: Simple File Save Diagnosis")
print("=" * 60)

output_dir = os.path.abspath('test_diagnosis')
print(f"Output directory: {output_dir}")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Created directory: {output_dir}")

import cv2

test_image = np.ones((100, 100), dtype=np.uint8) * 128
test_path = os.path.join(output_dir, 'test.png')

print(f"\nAttempting to save to: {test_path}")
success = cv2.imwrite(test_path, test_image)
print(f"cv2.imwrite returned: {success}")

print(f"\nFiles in directory after save: {os.listdir(output_dir)}")

if os.path.exists(test_path):
    print(f"File exists: {test_path}")
    print(f"File size: {os.path.getsize(test_path)} bytes")
else:
    print(f"File does NOT exist: {test_path}")

print(f"\nCurrent working directory: {os.getcwd()}")

import shutil
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
    print(f"\n[Cleanup] Removed test directory")

print("\n" + "=" * 60)
print("Test Complete")
print("=" * 60)
