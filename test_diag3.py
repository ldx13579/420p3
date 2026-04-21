import sys
sys.path.insert(0, '.')
import numpy as np

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer

test_data = 'Hello 3D Barcode!'

generator = Planar3DBarcode()
barcode = generator.encode_gray_3d(test_data)
print(f"Barcode shape: {barcode.shape}")

recognizer = PlanarRecognizer()

h, w = barcode.shape
print(f"\nImage size: {h}x{w}")

def get_divisors(n):
    divisors = []
    for i in range(5, min(n // 3 + 1, 50)):
        if n % i == 0:
            divisors.append(i)
    return divisors

h_divisors = get_divisors(h)
w_divisors = get_divisors(w)
common_divisors = [d for d in h_divisors if d in w_divisors]
print(f"\nCommon divisors: {common_divisors}")

quiet_zone = 4
valid_candidates = []
for candidate in common_divisors:
    total_modules = h // candidate
    grid_size = total_modules - 2 * quiet_zone
    if grid_size >= 7:
        valid_candidates.append(candidate)
        print(f"  Candidate {candidate}: total_modules={total_modules}, grid_size={grid_size}")

print(f"\nValid candidates: {valid_candidates}")

print("\n=== Calculating gradient estimate ===")
gradients = np.gradient(barcode.astype(np.float64))
grad_magnitude = np.sqrt(gradients[0]**2 + gradients[1]**2)

row_means = np.mean(grad_magnitude, axis=1)
col_means = np.mean(grad_magnitude, axis=0)

def find_peaks(signal, min_distance=5):
    peaks = []
    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i-1] and signal[i] > signal[i+1]:
            if not peaks or i - peaks[-1] >= min_distance:
                peaks.append(i)
    return peaks

row_peaks = find_peaks(row_means, min_distance=5)
col_peaks = find_peaks(col_means, min_distance=5)

print(f"Row peaks: {row_peaks}")
print(f"Col peaks: {col_peaks}")

row_module_size = 10
col_module_size = 10

if len(row_peaks) >= 3:
    row_distances = np.diff(row_peaks)
    valid_distances = [d for d in row_distances if d >= 5 and d <= min(h, w) // 3]
    if len(valid_distances) > 0:
        row_module_size = int(np.median(valid_distances))
        print(f"Row distances: {row_distances}")
        print(f"Valid row distances: {valid_distances}")
        print(f"Row module size (median): {row_module_size}")

if len(col_peaks) >= 3:
    col_distances = np.diff(col_peaks)
    valid_distances = [d for d in col_distances if d >= 5 and d <= min(h, w) // 3]
    if len(valid_distances) > 0:
        col_module_size = int(np.median(valid_distances))
        print(f"Col distances: {col_distances}")
        print(f"Valid col distances: {valid_distances}")
        print(f"Col module size (median): {col_module_size}")

gradient_estimate = (row_module_size + col_module_size) // 2
print(f"\nGradient estimate: {gradient_estimate}")

if len(valid_candidates) > 1:
    best_candidate = min(valid_candidates, key=lambda x: abs(x - gradient_estimate))
    print(f"Best candidate: {best_candidate}")
    print(f"  Distance to {valid_candidates[0]}: {abs(valid_candidates[0] - gradient_estimate)}")
    print(f"  Distance to {valid_candidates[1]}: {abs(valid_candidates[1] - gradient_estimate)}")

print("\n=== Actual recognition ===")
result = recognizer.recognize_gray_3d(barcode)
print(f"Module size: {result['module_size']}")
print(f"Decoded: {repr(result['decoded_data'].rstrip(chr(0)))}")
