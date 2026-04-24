import sys
sys.path.insert(0, '.')
import numpy as np

print("=" * 60)
print("3D Barcode Recognition System - Full Test")
print("=" * 60)

from generator.planar_barcode import Planar3DBarcode
from generator.stereoscopic_barcode import Stereoscopic3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from recognition.stereoscopic_recognizer import StereoscopicRecognizer
from preprocessing.image_preprocessor import ImagePreprocessor
from preprocessing.depth_processor import DepthProcessor
from utils import text_to_binary, binary_to_text

test_data = 'Hello 3D Barcode!'
print(f"\nTest data: {repr(test_data)}")
print(f"Original binary length: {len(text_to_binary(test_data))} bits")

all_passed = True

print("\n" + "-" * 60)
print("Test 1: Planar Gray 3D Barcode")
print("-" * 60)

generator = Planar3DBarcode()
recognizer = PlanarRecognizer()

barcode_gray = generator.encode_gray_3d(test_data)
print(f"[OK] Generated gray barcode shape: {barcode_gray.shape}")

result_gray = recognizer.recognize_gray_3d(barcode_gray)
print(f"[OK] Recognized gray barcode")
print(f"   - Module size: {result_gray['module_size']}")
print(f"   - Gray levels: {result_gray['gray_levels']}")
decoded_gray = result_gray['decoded_data'].rstrip('\x00')
print(f"   - Decoded: {repr(decoded_gray)}")

if decoded_gray == test_data:
    print("[OK] Gray barcode test PASSED!")
else:
    print(f"[FAIL] Gray barcode test FAILED! Expected {repr(test_data)}")
    all_passed = False

print("\n" + "-" * 60)
print("Test 2: Planar Color 3D Barcode")
print("-" * 60)

barcode_color = generator.encode_color_3d(test_data)
print(f"[OK] Generated color barcode shape: {barcode_color.shape}")

result_color = recognizer.recognize_color_3d(barcode_color)
print(f"[OK] Recognized color barcode")
print(f"   - Module size: {result_color['module_size']}")
decoded_color = result_color['decoded_data'].rstrip('\x00')
print(f"   - Decoded: {repr(decoded_color)}")

if decoded_color == test_data:
    print("[OK] Color barcode test PASSED!")
else:
    print(f"[FAIL] Color barcode test FAILED! Expected {repr(test_data)}")
    all_passed = False

print("\n" + "-" * 60)
print("Test 3: Stereoscopic 3D Barcode")
print("-" * 60)

stereo_gen = Stereoscopic3DBarcode()
stereo_rec = StereoscopicRecognizer()

intensity_map, depth_map, point_cloud = stereo_gen.encode_stereoscopic_3d(test_data)
print(f"[OK] Generated stereoscopic barcode")
print(f"   - Intensity shape: {intensity_map.shape}")
print(f"   - Depth shape: {depth_map.shape}")
print(f"   - Point cloud shape: {point_cloud.shape}")

result_stereo = stereo_rec.recognize_stereoscopic_3d(intensity_map, depth_map)
print(f"[OK] Recognized stereoscopic barcode")
decoded_stereo = result_stereo['decoded_data'].rstrip('\x00')
print(f"   - Decoded: {repr(decoded_stereo)}")
print(f"   - Confidence: {result_stereo['confidence']:.2f}")

if decoded_stereo == test_data:
    print("[OK] Stereoscopic barcode test PASSED!")
else:
    print(f"[FAIL] Stereoscopic barcode test FAILED! Expected {repr(test_data)}")
    all_passed = False

print("\n" + "-" * 60)
print("Test 4: Image Preprocessing")
print("-" * 60)

preprocessor = ImagePreprocessor()

preprocessed = preprocessor.preprocess(barcode_gray, 
                                         denoise_method='gaussian',
                                         binarize_method='otsu')
print(f"[OK] Preprocessed gray barcode")
print(f"   - Grayscale shape: {preprocessed['grayscale'].shape}")
print(f"   - Denoised shape: {preprocessed['denoised'].shape}")
print(f"   - Binarized shape: {preprocessed['binarized'].shape}")
print("[OK] Image preprocessing test PASSED!")

print("\n" + "-" * 60)
print("Test 5: Depth Processing")
print("-" * 60)

depth_proc = DepthProcessor()

depth_result = depth_proc.process_depth(depth_map)
print(f"[OK] Processed depth map")
print(f"   - Normalized depth: {depth_result['normalized'].shape}")
print(f"   - Denoised depth: {depth_result['denoised'].shape}")
print(f"   - Segmented depth: {depth_result['segmented'].shape}")
print(f"   - Surface normals: {depth_result['surface_normals'].shape}")
print("[OK] Depth processing test PASSED!")

print("\n" + "=" * 60)
print("Test 6: Noise Robustness Test")
print("=" * 60)

from utils import add_micro_nano_noise

print("\nAdding micro-nano printing noise...")
noisy_barcode = add_micro_nano_noise(barcode_gray, std_dev=5.0)

result_noisy = recognizer.recognize_gray_3d(noisy_barcode)
decoded_noisy = result_noisy['decoded_data'].rstrip('\x00')
print(f"[OK] Recognized noisy barcode")
print(f"   - Decoded: {repr(decoded_noisy)}")
print(f"   - Module size: {result_noisy['module_size']}")

if decoded_noisy == test_data:
    print("[OK] Noise robustness test PASSED!")
else:
    print(f"[FAIL] Noise robustness test FAILED!")
    all_passed = False

print("\n" + "=" * 60)
if all_passed:
    print("ALL TESTS PASSED!")
else:
    print("SOME TESTS FAILED!")
print("=" * 60)
