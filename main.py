import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from generator.planar_barcode import Planar3DBarcode
from generator.stereoscopic_barcode import Stereoscopic3DBarcode
from preprocessing.image_preprocessor import ImagePreprocessor
from preprocessing.depth_processor import DepthProcessor
from recognition.planar_recognizer import PlanarRecognizer
from recognition.stereoscopic_recognizer import StereoscopicRecognizer
from visualization.visualizer import Visualizer


def demo_gray_3d_barcode(data: str = "Hello 3D Barcode!"):
    print("=" * 60)
    print("演示1: 平面三维灰度条形码")
    print("=" * 60)
    print(f"\n原始数据: {data}")
    
    generator = Planar3DBarcode()
    barcode_image = generator.encode_gray_3d(data)
    print(f"\n条码图像尺寸: {barcode_image.shape}")
    print(f"灰度等级: {generator.gray_levels}")
    
    preprocessor = ImagePreprocessor()
    preprocessed = preprocessor.preprocess(barcode_image, is_color=False)
    
    recognizer = PlanarRecognizer()
    recognition_result = recognizer.recognize_gray_3d(barcode_image)
    
    decoded_data = recognition_result['decoded_data']
    print(f"\n解码结果: {decoded_data}")
    print(f"解码准确率: {'100%' if decoded_data == data else '失败'}")
    
    return {
        'original_data': data,
        'barcode_image': barcode_image,
        'preprocessed': preprocessed,
        'recognition_result': recognition_result
    }


def demo_color_3d_barcode(data: str = "Color 3D Code!"):
    print("\n" + "=" * 60)
    print("演示2: 平面三维彩色条形码")
    print("=" * 60)
    print(f"\n原始数据: {data}")
    
    generator = Planar3DBarcode()
    barcode_image = generator.encode_color_3d(data)
    print(f"\n条码图像尺寸: {barcode_image.shape}")
    print(f"色彩编码: HSV ({Config.HSV_HUE_BINS}色相, {Config.HSV_SAT_BINS}饱和度, {Config.HSV_VAL_BINS}明度)")
    
    preprocessor = ImagePreprocessor()
    preprocessed = preprocessor.preprocess(barcode_image, is_color=True)
    
    recognizer = PlanarRecognizer()
    recognition_result = recognizer.recognize_color_3d(barcode_image)
    
    decoded_data = recognition_result['decoded_data']
    print(f"\n解码结果: {decoded_data}")
    print(f"解码准确率: {'100%' if decoded_data == data else '失败'}")
    
    return {
        'original_data': data,
        'barcode_image': barcode_image,
        'preprocessed': preprocessed,
        'recognition_result': recognition_result
    }


def demo_stereoscopic_3d_barcode(data: str = "3D Stereo Code!"):
    print("\n" + "=" * 60)
    print("演示3: 立体三维条形码 (基于笛卡尔三维空间坐标)")
    print("=" * 60)
    print(f"\n原始数据: {data}")
    
    generator = Stereoscopic3DBarcode()
    intensity_image, depth_image, point_cloud = generator.encode_stereoscopic_3d(data)
    print(f"\n强度图像尺寸: {intensity_image.shape}")
    print(f"深度图像尺寸: {depth_image.shape}")
    print(f"点云数据点数: {len(point_cloud)}")
    print(f"深度等级: {generator.depth_levels}")
    print(f"微纳米噪声标准差: {generator.micro_nano_noise_std}")
    
    depth_proc = DepthProcessor()
    depth_processed = depth_proc.process_depth(depth_image, intensity_image)
    
    recognizer = StereoscopicRecognizer()
    recognition_result = recognizer.recognize_stereoscopic_3d(
        intensity_image, depth_image, point_cloud
    )
    
    decoded_data = recognition_result['decoded_data']
    confidence = recognition_result.get('confidence', 0.0)
    print(f"\n解码结果: {decoded_data}")
    print(f"识别置信度: {confidence:.2%}")
    print(f"解码准确率: {'100%' if decoded_data == data else '失败'}")
    
    return {
        'original_data': data,
        'intensity_image': intensity_image,
        'depth_image': depth_image,
        'point_cloud': point_cloud,
        'depth_processed': depth_processed,
        'recognition_result': recognition_result
    }


def demo_uneven_surface_simulation():
    print("\n" + "=" * 60)
    print("演示4: 凹凸不平表面的立体条码识别")
    print("=" * 60)
    
    data = "Uneven Surface Test!"
    print(f"\n原始数据: {data}")
    
    generator = Stereoscopic3DBarcode()
    intensity_image, depth_image, _ = generator.encode_stereoscopic_3d(data, add_noise=True)
    
    print("\n模拟凹凸不平表面...")
    uneven_intensity, uneven_depth = generator.simulate_uneven_surface(
        intensity_image, depth_image, amplitude=15.0, frequency=0.08
    )
    
    print("添加印刷噪声...")
    noisy_intensity = generator.add_printing_noise(uneven_intensity)
    
    recognizer = StereoscopicRecognizer()
    recognition_result = recognizer.recognize_stereoscopic_3d(
        noisy_intensity, uneven_depth
    )
    
    decoded_data = recognition_result['decoded_data']
    confidence = recognition_result.get('confidence', 0.0)
    
    print(f"\n解码结果: {decoded_data}")
    print(f"识别置信度: {confidence:.2%}")
    print(f"解码准确率: {'100%' if decoded_data == data else '失败'}")
    
    return {
        'original_data': data,
        'original_intensity': intensity_image,
        'original_depth': depth_image,
        'uneven_intensity': uneven_intensity,
        'uneven_depth': uneven_depth,
        'noisy_intensity': noisy_intensity,
        'recognition_result': recognition_result
    }


def demo_visualization():
    print("\n" + "=" * 60)
    print("演示5: 可视化展示 (用于答辩演示)")
    print("=" * 60)
    
    data = "Visualization Demo!"
    
    generator = Planar3DBarcode()
    barcode_image = generator.encode_gray_3d(data)
    
    preprocessor = ImagePreprocessor()
    preprocessed = preprocessor.preprocess(barcode_image, is_color=False)
    
    recognizer = PlanarRecognizer()
    recognition_result = recognizer.recognize_gray_3d(barcode_image)
    
    visualizer = Visualizer()
    
    print("\n生成可视化图表...")
    
    fig1 = visualizer.show_preprocessing_steps(preprocessed, "图像预处理流程演示")
    
    fig2 = visualizer.show_decoding_process(recognition_result, barcode_type='gray', 
                                               title="解码过程演示")
    
    fig3 = visualizer.show_all_steps_demo(
        barcode_image, preprocessed, recognition_result,
        barcode_type='灰度3D条码',
        title="完整识别流程演示"
    )
    
    print("可视化图表已生成")
    
    return {
        'figures': [fig1, fig2, fig3],
        'visualizer': visualizer
    }


def run_all_demos(show_plots: bool = True):
    print("\n" + "#" * 60)
    print("# 三维条形码识别算法演示系统")
    print("# 基于Python的完整实现")
    print("#" * 60)
    
    results = {}
    
    results['gray_demo'] = demo_gray_3d_barcode()
    results['color_demo'] = demo_color_3d_barcode()
    results['stereo_demo'] = demo_stereoscopic_3d_barcode()
    results['uneven_demo'] = demo_uneven_surface_simulation()
    results['visualization'] = demo_visualization()
    
    print("\n" + "=" * 60)
    print("所有演示完成!")
    print("=" * 60)
    
    if show_plots and results['visualization']['visualizer']:
        print("\n显示可视化图表...")
        results['visualization']['visualizer'].show()
    
    return results


if __name__ == "__main__":
    run_all_demos(show_plots=False)
