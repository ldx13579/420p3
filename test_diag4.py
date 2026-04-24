import sys
sys.path.insert(0, '.')
import numpy as np

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from config import Config

test_data = 'Hello 3D Barcode!'

generator = Planar3DBarcode()
barcode = generator.encode_gray_3d(test_data)
print(f"Barcode shape: {barcode.shape}")

recognizer = PlanarRecognizer()
print(f"\nRecognizer config:")
print(f"  module_size: {recognizer.module_size}")
print(f"  quiet_zone: {recognizer.quiet_zone}")
print(f"  gray_levels: {recognizer.gray_levels}")

print(f"\nConfig.QUIET_ZONE: {Config.QUIET_ZONE}")

print("\n=== Calling _estimate_module_size directly ===")

def debug_estimate_module_size(recognizer, image):
    import cv2
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    h, w = gray.shape
    print(f"  Image size: {h}x{w}")
    
    gradients = np.gradient(gray.astype(np.float64))
    grad_magnitude = np.sqrt(gradients[0]**2 + gradients[1]**2)
    
    row_means = np.mean(grad_magnitude, axis=1)
    col_means = np.mean(grad_magnitude, axis=0)
    
    row_peaks = recognizer._find_peaks(row_means, min_distance=5)
    col_peaks = recognizer._find_peaks(col_means, min_distance=5)
    
    print(f"  Row peaks: {row_peaks}")
    print(f"  Col peaks: {col_peaks}")
    
    row_module_size = recognizer.module_size
    col_module_size = recognizer.module_size
    
    if len(row_peaks) >= 3:
        row_distances = np.diff(row_peaks)
        valid_distances = [d for d in row_distances if d >= 5 and d <= min(h, w) // 3]
        if len(valid_distances) > 0:
            row_module_size = int(np.median(valid_distances))
            print(f"  Row distances: {row_distances}")
            print(f"  Valid row distances: {valid_distances}")
            print(f"  Row module size (median): {row_module_size}")
    
    if len(col_peaks) >= 3:
        col_distances = np.diff(col_peaks)
        valid_distances = [d for d in col_distances if d >= 5 and d <= min(h, w) // 3]
        if len(valid_distances) > 0:
            col_module_size = int(np.median(valid_distances))
            print(f"  Col distances: {col_distances}")
            print(f"  Valid col distances: {valid_distances}")
            print(f"  Col module size (median): {col_module_size}")
    
    gradient_estimate = (row_module_size + col_module_size) // 2
    print(f"\n  Gradient estimate: {gradient_estimate}")
    
    def get_divisors(n):
        divisors = []
        for i in range(5, min(n // 3 + 1, 50)):
            if n % i == 0:
                divisors.append(i)
        return divisors
    
    h_divisors = get_divisors(h)
    w_divisors = get_divisors(w)
    common_divisors = [d for d in h_divisors if d in w_divisors]
    print(f"\n  Common divisors: {common_divisors}")
    
    valid_candidates = []
    for candidate in common_divisors:
        total_modules = h // candidate
        grid_size = total_modules - 2 * recognizer.quiet_zone
        if grid_size >= 7:
            valid_candidates.append(candidate)
            print(f"    Candidate {candidate}: total_modules={total_modules}, grid_size={grid_size} (quiet_zone={recognizer.quiet_zone})")
    
    print(f"\n  Valid candidates: {valid_candidates}")
    
    if len(valid_candidates) > 1:
        best_candidate = min(valid_candidates, key=lambda x: abs(x - gradient_estimate))
        print(f"  Best candidate (closest to {gradient_estimate}): {best_candidate}")
        for c in valid_candidates:
            print(f"    Distance to {c}: {abs(c - gradient_estimate)}")
        return best_candidate
    elif len(valid_candidates) == 1:
        print(f"  Only one valid candidate: {valid_candidates[0]}")
        return valid_candidates[0]
    else:
        print(f"  No valid candidates, using gradient estimate: {gradient_estimate}")
        return gradient_estimate

result = debug_estimate_module_size(recognizer, barcode)
print(f"\n=== Final result: {result} ===")

print("\n=== Actual recognizer.recognize_gray_3d ===")
result2 = recognizer.recognize_gray_3d(barcode)
print(f"  Module size: {result2['module_size']}")
print(f"  Decoded (raw): {repr(result2['decoded_data'])}")
print(f"  Decoded (stripped): {repr(result2['decoded_data'].rstrip(chr(0)))}")
