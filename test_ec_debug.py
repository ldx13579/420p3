import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("Debug: RS Error Correction Detailed Analysis")
print("=" * 60)

from error_correction import ErrorCorrection, binary_to_bytes, bytes_to_binary
from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer

test_data = "Hello EC!"

print(f"\nTest data: {repr(test_data)}")
print(f"Test data length: {len(test_data)}")

print("\n" + "-" * 60)
print("Step 1: Test direct RS encoding/decoding")
print("-" * 60)

ec = ErrorCorrection(ec_level='M')
nsym = ec.nsym
print(f"EC level: M, nsym = {nsym}")

original_bytes = test_data.encode('utf-8')
print(f"Original bytes: {list(original_bytes)}")
print(f"Original bytes length: {len(original_bytes)}")

encoded_bytes = ec.encode(original_bytes)
print(f"Encoded bytes: {list(encoded_bytes)}")
print(f"Encoded bytes length: {len(encoded_bytes)}")

decoded_bytes, num_errors = ec.decode(encoded_bytes)
print(f"Decoded bytes: {list(decoded_bytes)}")
print(f"Decoded bytes length: {len(decoded_bytes)}")
print(f"Errors corrected: {num_errors}")

decoded_text = decoded_bytes.decode('utf-8', errors='ignore')
print(f"Decoded text: {repr(decoded_text)}")
print(f"Direct RS test passed: {decoded_text == test_data}")

print("\n" + "-" * 60)
print("Step 2: Test binary_to_bytes / bytes_to_binary")
print("-" * 60)

from utils import text_to_binary

original_binary = text_to_binary(test_data)
print(f"Original binary length: {len(original_binary)}")
print(f"Original binary (first 64 bits): {original_binary[:64]}")

original_bytes_v2 = binary_to_bytes(original_binary)
print(f"Original bytes via binary_to_bytes: {list(original_bytes_v2)}")
print(f"Length: {len(original_bytes_v2)}")

encoded_bytes_v2 = ec.encode(original_bytes_v2)
print(f"Encoded bytes length: {len(encoded_bytes_v2)}")

encoded_binary = bytes_to_binary(encoded_bytes_v2)
print(f"Encoded binary length: {len(encoded_binary)}")
print(f"Encoded binary (first 64 bits): {encoded_binary[:64]}")

decoded_bytes_v2 = binary_to_bytes(encoded_binary)
print(f"Decoded bytes (from binary) length: {len(decoded_bytes_v2)}")
print(f"Decoded bytes (from binary): {list(decoded_bytes_v2)}")

final_decoded, errors = ec.decode(decoded_bytes_v2)
print(f"Final decoded bytes: {list(final_decoded)}")
print(f"Final decoded length: {len(final_decoded)}")

final_text = final_decoded.rstrip(b'\x00').decode('utf-8', errors='ignore')
print(f"Final text: {repr(final_text)}")
print(f"Binary conversion test passed: {final_text == test_data}")

print("\n" + "-" * 60)
print("Step 3: Generate and recognize barcode step by step")
print("-" * 60)

generator = Planar3DBarcode(error_correction=True, ec_level='M')
barcode = generator.encode_gray_3d(test_data)
print(f"Barcode shape: {barcode.shape}")
print(f"Generator EC enabled: {generator.error_correction_enabled}")

recognizer = PlanarRecognizer(error_correction=True)
result = recognizer.recognize_gray_3d(barcode)

print(f"\nRecognition result:")
print(f"  decoded_data: {repr(result.get('decoded_data', ''))}")
print(f"  error_correction_enabled: {result.get('error_correction_enabled')}")
print(f"  error_correction_level: {result.get('error_correction_level')}")
print(f"  corrections_applied: {result.get('corrections_applied', 0)}")

history = result.get('history', {})
if 'binary_data' in history:
    binary_data = history['binary_data']
    print(f"\n  binary_data length: {len(binary_data)}")
    
    data_bytes = binary_to_bytes(binary_data)
    print(f"  data_bytes length: {len(data_bytes)}")
    print(f"  data_bytes: {list(data_bytes)}")
    
    expected_length = len(test_data.encode('utf-8')) + nsym
    print(f"\n  Expected encoded length: {expected_length}")
    print(f"  Actual bytes length: {len(data_bytes)}")
    
    if len(data_bytes) > expected_length:
        print(f"\n  Using only first {expected_length} bytes:")
        data_bytes_trimmed = data_bytes[:expected_length]
        print(f"  Trimmed bytes: {list(data_bytes_trimmed)}")
        
        decoded_trimmed, errors = ec.decode(data_bytes_trimmed)
        print(f"  Decoded trimmed: {list(decoded_trimmed)}")
        print(f"  Decoded text: {repr(decoded_trimmed.rstrip(b'\x00').decode('utf-8', errors='ignore'))}")

print("\n" + "=" * 60)
print("Debug Complete")
print("=" * 60)
