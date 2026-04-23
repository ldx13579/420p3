import sys
import os
import numpy as np

print("=" * 60)
print("Test: Chinese Path Diagnosis")
print("=" * 60)

import cv2

test_image = np.ones((100, 100), dtype=np.uint8) * 128

print("\nTest 1: Save to path with Chinese characters...")
chinese_dir = os.path.abspath('test_chinese')
if not os.path.exists(chinese_dir):
    os.makedirs(chinese_dir)

chinese_path = os.path.join(chinese_dir, 'test.png')
print(f"   Path: {chinese_path}")

success = cv2.imwrite(chinese_path, test_image)
print(f"   cv2.imwrite returned: {success}")

if os.path.exists(chinese_path):
    print(f"   File exists: Yes")
    print(f"   File size: {os.path.getsize(chinese_path)} bytes")
else:
    print(f"   File exists: No")

print("\nTest 2: Try alternative method (cv2.imencode)...")
retval, buffer = cv2.imencode('.png', test_image)
print(f"   imencode returned: {retval}")

if retval:
    with open(chinese_path, 'wb') as f:
        f_write = f.write(buffer)
        print(f"   Wrote {f_write} bytes")
    
    if os.path.exists(chinese_path):
        print(f"   File exists after imencode: Yes")
        print(f"   File size: {os.path.getsize(chinese_path)} bytes")
    else:
        print(f"   File exists after imencode: No")

import shutil
if os.path.exists(chinese_dir):
    shutil.rmtree(chinese_dir)

print("\n" + "=" * 60)
print("Test Complete")
print("=" * 60)
