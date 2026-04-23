import sys
import os
sys.path.insert(0, '.')

print("=" * 60)
print("Test Reed-Solomon Error Correction")
print("=" * 60)

from error_correction import ReedSolomon, ErrorCorrection

print("\n1. Test basic RS encoding/decoding...")
nsym = 10
rs = ReedSolomon(nsym=nsym)

data = [65, 66, 67, 68, 69]
print(f"   Original data: {data}")

encoded = rs.encode(data)
print(f"   Encoded: {encoded}")
print(f"   Length: {len(encoded)} (data: {len(data)}, ecc: {len(encoded) - len(data)})")

print("\n2. Test decoding without errors...")
decoded, errors = rs.decode(encoded)
print(f"   Decoded: {decoded}")
print(f"   Errors corrected: {errors}")
print(f"   Match: {decoded == data}")

print("\n3. Test decoding with single error...")
corrupted = encoded.copy()
corrupted[2] = 100
print(f"   Corrupted: {corrupted}")

decoded, errors = rs.decode(corrupted)
print(f"   Decoded: {decoded}")
print(f"   Errors corrected: {errors}")
print(f"   Match: {decoded == data}")

print("\n4. Test decoding with multiple errors (up to nsym//2)...")
corrupted = encoded.copy()
corrupted[1] = 255
corrupted[4] = 0
print(f"   Corrupted: {corrupted}")

decoded, errors = rs.decode(corrupted)
print(f"   Decoded: {decoded}")
print(f"   Errors corrected: {errors}")
print(f"   Match: {decoded == data}")

print("\n5. Test ErrorCorrection class...")
ec = ErrorCorrection(ec_level='M')

original_data = b"Hello, 3D Barcode!"
print(f"   Original: {original_data}")

encoded_data = ec.encode(original_data)
print(f"   Encoded length: {len(encoded_data)}")

print("\n6. Test ErrorCorrection with errors...")
corrupted_list = list(encoded_data)
corrupted_list[5] = 0xFF
corrupted_list[10] = 0xAA
corrupted_list[15] = 0x55
corrupted_encoded = bytes(corrupted_list)

decoded_data, num_errors = ec.decode(corrupted_encoded)
print(f"   Corrupted data: {corrupted_list[:20]}...")
print(f"   Decoded: {decoded_data}")
print(f"   Errors corrected: {num_errors}")
print(f"   Match: {decoded_data == original_data}")

print("\n" + "=" * 60)
print("RS ERROR CORRECTION TESTS COMPLETED!")
print("=" * 60)
