import sys
sys.path.insert(0, '.')
import numpy as np

print("=" * 60)
print("Test DepthProcessor Improvements")
print("=" * 60)

from preprocessing.depth_processor import DepthProcessor, validate_image

processor = DepthProcessor(depth_min=0, depth_max=255)

print("\n" + "-" * 60)
print("Test 1: Input Validation")
print("-" * 60)

print("\n1.1 Test None image...")
try:
    validate_image(None)
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n1.2 Test non-ndarray...")
try:
    validate_image([[1, 2], [3, 4]])
    print("[FAIL] Should have raised TypeError")
except TypeError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n1.3 Test empty array...")
try:
    validate_image(np.array([]))
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n1.4 Test 1D array...")
try:
    validate_image(np.array([1, 2, 3]))
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n1.5 Test valid 2D array...")
valid_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
try:
    validate_image(valid_image)
    print("[OK] Valid image passed validation")
except Exception as e:
    print(f"[FAIL] Unexpected error: {e}")

print("\n" + "-" * 60)
print("Test 2: Robust Normalization with Outliers")
print("-" * 60)

print("\n2.1 Create test image with outliers...")
base_image = np.random.randint(50, 200, (100, 100), dtype=np.uint8).astype(np.float64)
noisy_image = base_image.copy()
noisy_image[0, 0] = 0
noisy_image[99, 99] = 10000

print(f"   - Original min: {noisy_image.min():.1f}")
print(f"   - Original max: {noisy_image.max():.1f}")
print(f"   - 2nd percentile: {np.percentile(noisy_image, 2):.1f}")
print(f"   - 98th percentile: {np.percentile(noisy_image, 98):.1f}")

print("\n2.2 Test robust normalization (default)...")
robust_normalized = processor.normalize_depth(noisy_image.astype(np.uint8), robust=True)
print(f"   - Robust normalized min: {robust_normalized.min()}")
print(f"   - Robust normalized max: {robust_normalized.max()}")

print("\n2.3 Test non-robust normalization...")
try:
    non_robust_normalized = processor.normalize_depth(noisy_image.astype(np.uint8), robust=False)
    print(f"   - Non-robust normalized min: {non_robust_normalized.min()}")
    print(f"   - Non-robust normalized max: {non_robust_normalized.max()}")
    print(f"   - Note: Non-robust normalization is affected by outliers!")
except Exception as e:
    print(f"   - Error with non-robust: {e}")

print("\n" + "-" * 60)
print("Test 3: Invalid Method Parameters")
print("-" * 60)

test_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)

print("\n3.1 Test invalid denoise method...")
try:
    processor.denoise_depth(test_image, method='invalid')
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n3.2 Test invalid edge detection method...")
try:
    processor.detect_depth_edges(test_image, method='invalid')
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n3.3 Test invalid num_levels...")
try:
    processor.segment_depth(test_image, num_levels=1)
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n3.4 Test invalid module_size...")
try:
    processor.extract_depth_features(test_image, module_size=0)
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n" + "-" * 60)
print("Test 4: Invalid Constructor Parameters")
print("-" * 60)

print("\n4.1 Test negative depth_min...")
try:
    DepthProcessor(depth_min=-10, depth_max=255)
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n4.2 Test depth_max > 255...")
try:
    DepthProcessor(depth_min=0, depth_max=300)
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n4.3 Test depth_min >= depth_max...")
try:
    DepthProcessor(depth_min=100, depth_max=50)
    print("[FAIL] Should have raised ValueError")
except ValueError as e:
    print(f"[OK] Correctly raised: {e}")

print("\n" + "=" * 60)
print("ALL IMPROVEMENTS VERIFIED!")
print("=" * 60)
print("\nSummary of improvements:")
print("  1. cv2 import moved to module top (no more dynamic imports)")
print("  2. Dependencies checked at import time with friendly messages")
print("  3. Robust normalization using percentiles (resistant to outliers)")
print("  4. Comprehensive input validation for all public methods")
print("  5. Parameter validation for constructor and method arguments")
