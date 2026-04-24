#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
详细调试灰度条码RS纠错码集成问题
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from error_correction import ErrorCorrection, binary_to_bytes, bytes_to_binary
from utils import text_to_binary, binary_to_text

def debug_gray_barcode():
    """详细调试灰度条码"""
    print("=" * 70)
    print("详细调试灰度条码RS纠错码集成")
    print("=" * 70)
    
    test_text = "测试RS纠错码功能"
    print(f"原始文本: {test_text}")
    print(f"原始文本UTF-8编码: {test_text.encode('utf-8').hex()}")
    print(f"原始字节长度: {len(test_text.encode('utf-8'))}")
    print()
    
    generator = Planar3DBarcode(error_correction=True, ec_level='M')
    print(f"生成器纠错状态: {'启用' if generator.error_correction_enabled else '未启用'}")
    
    binary_data = text_to_binary(test_text)
    print(f"原始二进制数据长度: {len(binary_data)} bits")
    print(f"原始二进制数据: {binary_data[:80]}...")
    
    data_bytes = binary_to_bytes(binary_data)
    print(f"原始字节数: {len(data_bytes)}")
    print(f"原始字节(hex): {data_bytes.hex()}")
    
    data_length = len(data_bytes)
    length_bytes = data_length.to_bytes(2, byteorder='big')
    print(f"长度字段(2字节): {length_bytes.hex()} = {data_length}")
    
    data_with_length = length_bytes + data_bytes
    print(f"带长度的数据(hex): {data_with_length.hex()}")
    print(f"带长度的数据长度: {len(data_with_length)}")
    
    ec = ErrorCorrection(ec_level='M')
    encoded_bytes = ec.encode(data_with_length)
    print(f"RS编码后(hex): {encoded_bytes.hex()}")
    print(f"RS编码后长度: {len(encoded_bytes)}")
    print()
    
    print("=" * 70)
    print("生成条码并检查格式信息")
    print("=" * 70)
    
    barcode = generator.encode_gray_3d(test_text)
    print(f"条码图像尺寸: {barcode.shape}")
    
    module_size = 10
    quiet_zone = 4
    quiet_pixels = quiet_zone * module_size
    
    barcode_no_quiet = barcode[quiet_pixels:-quiet_pixels, quiet_pixels:-quiet_pixels]
    print(f"去除静区后尺寸: {barcode_no_quiet.shape}")
    
    grid_size = barcode_no_quiet.shape[0] // module_size
    print(f"网格大小: {grid_size} x {grid_size}")
    
    grid = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for i in range(grid_size):
        for j in range(grid_size):
            y_start = i * module_size
            y_end = y_start + module_size
            x_start = j * module_size
            x_end = x_start + module_size
            module = barcode_no_quiet[y_start:y_end, x_start:x_end]
            grid[i, j] = int(np.mean(module))
    
    print(f"\n提取的网格:")
    print(f"  网格尺寸: {grid.shape}")
    print(f"  网格数据类型: {grid.dtype}")
    
    print(f"\n格式信息区域:")
    print(f"  grid[3, 0] = {grid[3, 0]}")
    print(f"  grid[3, 1] = {grid[3, 1]}")
    print(f"  grid[0, 3] = {grid[0, 3]}")
    print(f"  grid[1, 3] = {grid[1, 3]}")
    
    format_value = int(grid[3, 0])
    print(f"\n格式信息解析:")
    print(f"  原始format_value: {format_value}")
    
    level_idx = (format_value >> 4) & 0x3
    ec_level_idx = (format_value >> 1) & 0x7
    ec_enabled = (format_value & 0x1) == 1
    
    print(f"  level_idx (灰度级别索引): {level_idx}")
    print(f"  ec_level_idx (纠错级别索引): {ec_level_idx}")
    print(f"  ec_enabled (纠错启用): {ec_enabled}")
    
    gray_levels = 2 ** (level_idx + 1)
    print(f"  解析的灰度级别: {gray_levels}")
    
    ec_levels_list = ['L', 'M', 'Q', 'H']
    if 0 <= ec_level_idx < len(ec_levels_list):
        ec_level = ec_levels_list[ec_level_idx]
        print(f"  解析的纠错级别: {ec_level}")
    print()
    
    print("=" * 70)
    print("检查finder pattern")
    print("=" * 70)
    
    expected_pattern = np.array([
        [255, 0, 255],
        [0, 128, 0],
        [255, 0, 255]
    ], dtype=np.uint8)
    
    print(f"预期finder pattern:")
    print(expected_pattern)
    
    print(f"\n实际左上角finder pattern (grid[0:3, 0:3]):")
    print(grid[0:3, 0:3])
    
    print(f"\n实际右上角finder pattern (grid[0:3, -3:]):")
    print(grid[0:3, -3:])
    
    print(f"\n实际左下角finder pattern (grid[-3:, 0:3]):")
    print(grid[-3:, 0:3])
    print()
    
    print("=" * 70)
    print("使用识别器进行识别")
    print("=" * 70)
    
    recognizer = PlanarRecognizer(error_correction=True)
    result = recognizer.recognize_gray_3d(barcode)
    
    print(f"识别结果:")
    print(f"  decoded_data: {repr(result.get('decoded_data', '无'))}")
    print(f"  binary_data长度: {len(result.get('binary_data', ''))} bits")
    print(f"  error_correction_enabled: {result.get('error_correction_enabled')}")
    print(f"  error_correction_level: {result.get('error_correction_level')}")
    print(f"  corrections_applied: {result.get('corrections_applied')}")
    
    history = result.get('history', {})
    print(f"\n解码历史:")
    print(f"  estimated_module_size: {history.get('estimated_module_size')}")
    print(f"  detected_gray_levels: {history.get('detected_gray_levels')}")
    print(f"  format_info: {history.get('format_info')}")
    
    if 'binary_data' in history:
        binary_data_rec = history['binary_data']
        print(f"\n从条码提取的二进制数据:")
        print(f"  长度: {len(binary_data_rec)} bits")
        print(f"  前100位: {binary_data_rec[:100]}")
        
        data_bytes_rec = binary_to_bytes(binary_data_rec)
        print(f"\n转换为字节:")
        print(f"  字节数: {len(data_bytes_rec)}")
        print(f"  字节(hex): {data_bytes_rec.hex()}")
        
        print(f"\n尝试不同长度的RS解码:")
        nsym = 10
        for i in range(len(data_bytes_rec) - nsym, max(0, len(data_bytes_rec) - nsym - 20), -1):
            if i + nsym > len(data_bytes_rec):
                continue
            
            candidate_bytes = data_bytes_rec[:i + nsym]
            try:
                decoded_bytes, num_errors = ec.decode(candidate_bytes)
                
                if num_errors >= 0 and len(decoded_bytes) >= 2:
                    data_length = int.from_bytes(decoded_bytes[:2], byteorder='big')
                    
                    print(f"  候选长度 {len(candidate_bytes)} 字节: 解码成功, 错误数={num_errors}")
                    print(f"    解码后字节(hex): {decoded_bytes.hex()}")
                    print(f"    解析的长度字段: {data_length}")
                    
                    if data_length > 0 and data_length <= len(decoded_bytes) - 2:
                        actual_data = decoded_bytes[2:2 + data_length]
                        try:
                            decoded_text = actual_data.decode('utf-8')
                            print(f"    UTF-8解码: {repr(decoded_text)}")
                        except:
                            print(f"    UTF-8解码失败")
            except Exception as e:
                pass
    
    print()
    print("=" * 70)
    print("调试完成")
    print("=" * 70)

if __name__ == "__main__":
    debug_gray_barcode()
