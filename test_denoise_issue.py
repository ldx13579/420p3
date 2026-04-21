import sys
sys.path.insert(0, '.')
import numpy as np
import cv2

from generator.planar_barcode import Planar3DBarcode
from preprocessing.image_preprocessor import ImagePreprocessor
from recognition.planar_recognizer import PlanarRecognizer

test_data = 'Hello 3D Barcode!'

generator = Planar3DBarcode()
barcode = generator.encode_gray_3d(test_data)
print(f"Barcode shape: {barcode.shape}")

print("\n=== Preprocessing ===")
preprocessor = ImagePreprocessor()
preprocessed = preprocessor.preprocess(barcode, is_color=False)
denoised = preprocessed['denoised']
enhanced = preprocessed['enhanced']

print(f"Original barcode pixel sample (row 40): {barcode[40, 40:60]}")
print(f"Denoised barcode pixel sample (row 40): {denoised[40, 40:60]}")

recognizer = PlanarRecognizer()

def debug_estimate(recognizer, image, name):
    import cv2
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    h, w = gray.shape
    
    gradients = np.gradient(gray.astype(np.float64))
    grad_magnitude = np.sqrt(gradients[0]**2 + gradients[1]**2)
    
    row_means = np.mean(grad_magnitude, axis=1)
    col_means = np.mean(grad_magnitude, axis=0)
    
    row_peaks = recognizer._find_peaks(row_means, min_distance=5)
    col_peaks = recognizer._find_peaks(col_means, min_distance=5)
    
    print(f"\n--- {name} ---")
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
    print(f"  Gradient estimate: {gradient_estimate}")
    
    return gradient_estimate

print("\n=== Testing module size estimation on different images ===")

estimate_original = debug_estimate(recognizer, barcode, "Original")
estimate_denoised = debug_estimate(recognizer, denoised, "Denoised")
estimate_enhanced = debug_estimate(recognizer, enhanced, "Enhanced")

print("\n=== Summary ===")
print(f"Estimated module size (original): {estimate_original}")
print(f"Estimated module size (denoised): {estimate_denoised}")
print(f"Estimated module size (enhanced): {estimate_enhanced}")
print(f"Expected module size: 10")

print("\n=== Now testing actual recognizer ===")
result = recognizer.recognize_gray_3d(barcode)
print(f"  Module size returned: {result['module_size']}")
print(f"  Decoded (stripped): {repr(result['decoded_data'].rstrip(chr(0)))}")
