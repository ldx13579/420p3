#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的三维条码批量识别演示
展示批量生成、批量识别、导出结果的完整流程
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from batch_processor import BatchGenerator, BatchRecognizer


def demo_batch_workflow():
    """演示完整的批量处理流程"""
    print("=" * 70)
    print("三维条码批量识别完整演示")
    print("=" * 70)
    
    test_dir = os.path.join(os.path.dirname(__file__), "batch_demo_output")
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    test_data_list = [
        "第一个测试条码-中文内容",
        "Second barcode with English text",
        "第三组数据-包含数字12345",
        "Fourth test message with special chars !@#$%",
        "最后一个条码-测试完成",
        "Test barcode 6",
        "测试条码7-中文字符",
        "Barcode 8 - mixed content",
        "第九个测试条码",
        "Final barcode: 10th test"
    ]
    
    print(f"\n[步骤1] 批量生成 {len(test_data_list)} 个条码...")
    print("-" * 70)
    
    batch_gen = BatchGenerator(
        error_correction=True,
        ec_level='M'
    )
    
    generated = batch_gen.generate_batch(
        data_list=test_data_list,
        output_directory=test_dir,
        barcode_type='gray',
        prefix='test_gray'
    )
    
    print(f"\n成功生成 {len(generated)} 个灰度条码:")
    for g in generated:
        print(f"  ✓ {g['file_name']}: {g['original_data']}")
    
    print(f"\n[步骤2] 批量生成彩色条码...")
    print("-" * 70)
    
    generated_color = batch_gen.generate_batch(
        data_list=test_data_list[:5],
        output_directory=test_dir,
        barcode_type='color',
        prefix='test_color'
    )
    
    print(f"\n成功生成 {len(generated_color)} 个彩色条码:")
    for g in generated_color:
        print(f"  ✓ {g['file_name']}: {g['original_data']}")
    
    print(f"\n[步骤3] 批量识别所有条码...")
    print("-" * 70)
    
    batch_rec = BatchRecognizer(
        error_correction=True,
        ec_level='M',
        auto_correct=False
    )
    
    results = batch_rec.scan_directory(
        directory=test_dir,
        recursive=False,
        barcode_type='auto'
    )
    
    print(f"\n识别结果统计:")
    summary = batch_rec.get_summary()
    print(f"  总图像数: {summary['total_images']}")
    print(f"  成功识别: {summary['successful']}")
    print(f"  失败: {summary['failed']}")
    print(f"  成功率: {summary['success_rate']}")
    print(f"  总纠错数: {summary['total_corrections']}")
    
    print(f"\n详细识别结果:")
    for r in results:
        success = r.get('success', False)
        status = "✓" if success else "✗"
        decoded = r.get('decoded_data', '')
        file_name = r.get('file_name', 'unknown')
        barcode_type = r.get('barcode_type', 'unknown')
        corrections = r.get('corrections_applied', 0)
        
        if success:
            print(f"  {status} {file_name} ({barcode_type}): {decoded}")
            if corrections > 0:
                print(f"      (自动纠正了 {corrections} 个错误)")
        else:
            error = r.get('error', '未知错误')
            print(f"  {status} {file_name}: 识别失败 - {error}")
    
    print(f"\n[步骤4] 导出识别结果...")
    print("-" * 70)
    
    json_path = os.path.join(test_dir, "recognition_results.json")
    csv_path = os.path.join(test_dir, "recognition_results.csv")
    
    batch_rec.export_to_json(json_path)
    batch_rec.export_to_csv(csv_path)
    
    print(f"\n导出文件:")
    print(f"  ✓ JSON格式: {json_path}")
    print(f"  ✓ CSV格式: {csv_path}")
    
    print(f"\n[步骤5] 验证数据一致性...")
    print("-" * 70)
    
    original_data = {g['file_name']: g['original_data'] for g in generated}
    original_data.update({g['file_name']: g['original_data'] for g in generated_color})
    
    match_count = 0
    mismatch_count = 0
    
    for r in results:
        file_name = r.get('file_name', '')
        decoded = r.get('decoded_data', '')
        success = r.get('success', False)
        
        if success and file_name in original_data:
            original = original_data[file_name]
            if decoded == original:
                match_count += 1
                print(f"  ✓ {file_name}: 数据匹配")
            else:
                mismatch_count += 1
                print(f"  ✗ {file_name}: 数据不匹配")
                print(f"      原始: {original}")
                print(f"      识别: {decoded}")
    
    print(f"\n验证统计:")
    print(f"  数据匹配: {match_count}")
    print(f"  数据不匹配: {mismatch_count}")
    
    print("\n" + "=" * 70)
    print("批量识别演示完成!")
    print("=" * 70)
    print(f"\n生成的文件保存在: {test_dir}")
    print(f"  - 条码图像: test_gray_*.png, test_color_*.png")
    print(f"  - 识别结果: recognition_results.json, recognition_results.csv")
    
    return test_dir, results


def demo_with_error_correction():
    """演示RS纠错码的实际效果"""
    print("\n" + "=" * 70)
    print("演示: RS纠错码实际效果")
    print("=" * 70)
    
    from generator.planar_barcode import Planar3DBarcode
    from recognition.planar_recognizer import PlanarRecognizer
    import cv2
    
    test_text = "测试RS纠错码的纠错能力-包含中文字符"
    
    print(f"\n原始数据: {test_text}")
    
    generator = Planar3DBarcode(error_correction=True, ec_level='M')
    barcode = generator.encode_gray_3d(test_text)
    
    print(f"\n[1] 正常识别测试...")
    recognizer = PlanarRecognizer(error_correction=True)
    result_normal = recognizer.recognize_gray_3d(barcode)
    
    decoded_normal = result_normal.get('decoded_data', '')
    print(f"  正常识别结果: {decoded_normal}")
    print(f"  匹配: {decoded_normal == test_text}")
    
    print(f"\n[2] 添加噪声后识别测试...")
    
    noisy_barcode = barcode.copy()
    h, w = noisy_barcode.shape
    
    num_noise_blocks = 20
    for _ in range(num_noise_blocks):
        x = np.random.randint(0, w - 5)
        y = np.random.randint(0, h - 5)
        noise_value = np.random.randint(0, 256)
        noisy_barcode[y:y+5, x:x+5] = noise_value
    
    result_noisy = recognizer.recognize_gray_3d(noisy_barcode)
    decoded_noisy = result_noisy.get('decoded_data', '')
    corrections = result_noisy.get('corrections_applied', 0)
    
    print(f"  添加了 {num_noise_blocks} 个噪声块")
    print(f"  噪声识别结果: {decoded_noisy}")
    print(f"  自动纠正错误数: {corrections}")
    print(f"  数据匹配: {decoded_noisy == test_text}")
    
    print(f"\n[3] 无纠错码时的识别对比...")
    generator_no_ec = Planar3DBarcode(error_correction=False)
    barcode_no_ec = generator_no_ec.encode_gray_3d(test_text)
    
    recognizer_no_ec = PlanarRecognizer(error_correction=False)
    
    noisy_barcode_no_ec = barcode_no_ec.copy()
    for _ in range(num_noise_blocks):
        x = np.random.randint(0, w - 5)
        y = np.random.randint(0, h - 5)
        noise_value = np.random.randint(0, 256)
        noisy_barcode_no_ec[y:y+5, x:x+5] = noise_value
    
    result_no_ec = recognizer_no_ec.recognize_gray_3d(noisy_barcode_no_ec)
    decoded_no_ec = result_no_ec.get('decoded_data', '')
    
    print(f"  无纠错码识别结果: {repr(decoded_no_ec)}")
    print(f"  数据匹配: {decoded_no_ec == test_text}")
    
    print("\n" + "=" * 70)
    print("纠错码演示完成!")
    print("=" * 70)


if __name__ == "__main__":
    test_dir, results = demo_batch_workflow()
    
    demo_with_error_correction()
    
    print(f"\n\n提示: 要清理测试文件，请手动删除目录: {test_dir}")
