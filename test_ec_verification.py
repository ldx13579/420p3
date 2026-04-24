#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RS纠错码和批量识别功能验证测试
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generator.planar_barcode import Planar3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from batch_processor import BatchGenerator, BatchRecognizer
from error_correction import ErrorCorrection, binary_to_bytes, bytes_to_binary

def test_ec_basic():
    """测试RS纠错码基本功能"""
    print("=" * 60)
    print("测试1: RS纠错码基本功能")
    print("=" * 60)
    
    ec = ErrorCorrection(ec_level='M')
    print(f"纠错级别: M, 可纠正字节数: {ec.nsym}")
    
    test_data = "Hello, 三维条码!"
    data_bytes = test_data.encode('utf-8')
    
    data_length = len(data_bytes)
    length_bytes = data_length.to_bytes(2, byteorder='big')
    data_with_length = length_bytes + data_bytes
    
    encoded = ec.encode(data_with_length)
    print(f"原始数据长度: {len(data_bytes)} 字节")
    print(f"编码后长度: {len(encoded)} 字节 (增加了 {len(encoded) - len(data_with_length)} 个纠错字节)")
    
    decoded, errors = ec.decode(encoded)
    print(f"解码成功: {errors >= 0}, 纠正错误数: {errors}")
    
    if len(decoded) >= 2:
        recovered_length = int.from_bytes(decoded[:2], byteorder='big')
        print(f"解码后的长度字段: {recovered_length}")
        if recovered_length > 0 and recovered_length <= len(decoded) - 2:
            recovered_data = decoded[2:2 + recovered_length]
            recovered_text = recovered_data.decode('utf-8', errors='ignore')
            print(f"恢复的文本: {recovered_text}")
            print(f"匹配: {recovered_text == test_data}")
    
    print()

def test_gray_barcode_ec():
    """测试灰度条码RS纠错码集成"""
    print("=" * 60)
    print("测试2: 灰度条码RS纠错码集成")
    print("=" * 60)
    
    test_text = "测试RS纠错码功能"
    
    generator = Planar3DBarcode(error_correction=True, ec_level='M')
    print(f"生成器纠错功能: {'启用' if generator.error_correction_enabled else '未启用'}")
    
    barcode = generator.encode_gray_3d(test_text)
    print(f"条码图像尺寸: {barcode.shape}")
    
    recognizer = PlanarRecognizer(error_correction=True)
    result = recognizer.recognize_gray_3d(barcode)
    
    print(f"识别结果: {result.get('decoded_data', '无')}")
    print(f"纠错启用: {result.get('error_correction_enabled')}")
    print(f"纠错级别: {result.get('error_correction_level')}")
    print(f"纠正错误数: {result.get('corrections_applied')}")
    
    decoded = result.get('decoded_data', '').rstrip('\x00')
    print(f"解码文本: {decoded}")
    print(f"匹配: {decoded == test_text}")
    
    print()

def test_color_barcode_ec():
    """测试彩色条码RS纠错码集成"""
    print("=" * 60)
    print("测试3: 彩色条码RS纠错码集成")
    print("=" * 60)
    
    test_text = "Color 3D Barcode Test"
    
    generator = Planar3DBarcode(error_correction=True, ec_level='M')
    print(f"生成器纠错功能: {'启用' if generator.error_correction_enabled else '未启用'}")
    
    barcode = generator.encode_color_3d(test_text)
    print(f"条码图像尺寸: {barcode.shape}")
    
    recognizer = PlanarRecognizer(error_correction=True)
    result = recognizer.recognize_color_3d(barcode)
    
    print(f"识别结果: {result.get('decoded_data', '无')}")
    print(f"纠错启用: {result.get('error_correction_enabled')}")
    print(f"纠错级别: {result.get('error_correction_level')}")
    print(f"纠正错误数: {result.get('corrections_applied')}")
    
    decoded = result.get('decoded_data', '').rstrip('\x00')
    print(f"解码文本: {decoded}")
    print(f"匹配: {decoded == test_text}")
    
    print()

def test_batch_processor():
    """测试批量处理器"""
    print("=" * 60)
    print("测试4: 批量生成和识别功能")
    print("=" * 60)
    
    test_dir = os.path.join(os.path.dirname(__file__), "test_batch_temp")
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    test_data_list = [
        "第一个条码数据",
        "Second barcode data",
        "第三组测试信息",
        "Fourth test message",
        "最后一个条码"
    ]
    
    print(f"批量生成 {len(test_data_list)} 个条码...")
    batch_gen = BatchGenerator(error_correction=True, ec_level='M')
    generated = batch_gen.generate_batch(
        data_list=test_data_list,
        output_directory=test_dir,
        barcode_type='gray',
        prefix='test_barcode'
    )
    
    print(f"成功生成: {len(generated)} 个条码")
    for g in generated:
        print(f"  - {g.get('file_name', 'unknown')}: {g.get('original_data', '')}")
    
    print(f"\n批量识别...")
    batch_rec = BatchRecognizer(error_correction=True, ec_level='M', auto_correct=False)
    results = batch_rec.scan_directory(test_dir, recursive=False, barcode_type='planar')
    
    print(f"\n识别结果:")
    for r in results:
        success = r.get('success', False)
        status = "✓" if success else "✗"
        decoded = r.get('decoded_data', '')
        file_name = r.get('file_name', 'unknown')
        print(f"  {status} {file_name}: {decoded}")
    
    summary = batch_rec.get_summary()
    print(f"\n统计:")
    print(f"  总图像数: {summary.get('total_images', 0)}")
    print(f"  成功识别: {summary.get('successful', 0)}")
    print(f"  失败: {summary.get('failed', 0)}")
    print(f"  成功率: {summary.get('success_rate', 'N/A')}")
    
    json_path = os.path.join(test_dir, "results.json")
    csv_path = os.path.join(test_dir, "results.csv")
    
    batch_rec.export_to_json(json_path)
    batch_rec.export_to_csv(csv_path)
    
    print(f"\n导出文件:")
    print(f"  - JSON: {json_path} (存在: {os.path.exists(json_path)})")
    print(f"  - CSV: {csv_path} (存在: {os.path.exists(csv_path)})")
    
    for file in os.listdir(test_dir):
        file_path = os.path.join(test_dir, file)
        if os.path.isfile(file_path):
            os.remove(file_path)
    os.rmdir(test_dir)
    print(f"\n清理临时目录完成")
    
    print()

def test_ec_with_errors():
    """测试RS纠错码实际纠错能力"""
    print("=" * 60)
    print("测试5: RS纠错码实际纠错能力")
    print("=" * 60)
    
    ec = ErrorCorrection(ec_level='M')
    max_errors = ec.nsym // 2
    print(f"纠错级别: M, 最大可纠正错误数: {max_errors} 字节")
    
    test_data = "纠错能力测试"
    data_bytes = test_data.encode('utf-8')
    
    data_length = len(data_bytes)
    length_bytes = data_length.to_bytes(2, byteorder='big')
    data_with_length = length_bytes + data_bytes
    
    encoded = ec.encode(data_with_length)
    print(f"原始数据长度: {len(data_bytes)} 字节")
    print(f"编码后长度: {len(encoded)} 字节")
    
    corrupted = bytearray(encoded)
    for i in range(min(max_errors, len(corrupted))):
        corrupted[i] = (corrupted[i] + 128) % 256
    
    print(f"注入了 {min(max_errors, len(corrupted))} 个错误字节")
    
    decoded, errors = ec.decode(bytes(corrupted))
    print(f"解码结果: {'成功' if errors >= 0 else '失败'}")
    print(f"检测到的错误数: {errors}")
    
    if errors >= 0 and len(decoded) >= 2:
        recovered_length = int.from_bytes(decoded[:2], byteorder='big')
        if recovered_length > 0 and recovered_length <= len(decoded) - 2:
            recovered_data = decoded[2:2 + recovered_length]
            recovered_text = recovered_data.decode('utf-8', errors='ignore')
            print(f"恢复的文本: {recovered_text}")
            print(f"匹配: {recovered_text == test_data}")
    
    print()

def main():
    print("\n" + "=" * 60)
    print("RS纠错码和批量识别功能验证")
    print("=" * 60 + "\n")
    
    test_ec_basic()
    test_gray_barcode_ec()
    test_color_barcode_ec()
    test_batch_processor()
    test_ec_with_errors()
    
    print("=" * 60)
    print("所有测试完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()
