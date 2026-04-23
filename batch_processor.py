import os
import json
import csv
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import sys

try:
    import cv2
except ImportError:
    raise ImportError(
        "缺少依赖库 'opencv-python'。请运行: pip install opencv-python"
    )

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from generator.planar_barcode import Planar3DBarcode
from generator.stereoscopic_barcode import Stereoscopic3DBarcode
from recognition.planar_recognizer import PlanarRecognizer
from recognition.stereoscopic_recognizer import StereoscopicRecognizer
from image_correction import ImageCorrector, BarcodeLocator
from error_correction import ErrorCorrection, binary_to_bytes, bytes_to_binary


def validate_directory(path: str, param_name: str = "directory") -> None:
    if not os.path.exists(path):
        raise ValueError(f"{param_name} 不存在: {path}")
    if not os.path.isdir(path):
        raise ValueError(f"{param_name} 不是目录: {path}")


def validate_file(path: str, param_name: str = "file") -> None:
    if not os.path.exists(path):
        raise ValueError(f"{param_name} 不存在: {path}")
    if not os.path.isfile(path):
        raise ValueError(f"{param_name} 不是文件: {path}")


class BatchRecognizer:
    SUPPORTED_FORMATS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')
    
    def __init__(self,
                 module_size: int = Config.MODULE_SIZE,
                 quiet_zone: int = Config.QUIET_ZONE,
                 gray_levels: int = Config.GRAY_LEVELS,
                 error_correction: bool = True,
                 ec_level: str = 'M',
                 auto_correct: bool = True):
        
        self.module_size = module_size
        self.quiet_zone = quiet_zone
        self.gray_levels = gray_levels
        
        self.planar_recognizer = PlanarRecognizer(
            module_size=module_size,
            quiet_zone=quiet_zone,
            gray_levels=gray_levels
        )
        self.stereo_recognizer = StereoscopicRecognizer()
        
        self.image_corrector = ImageCorrector()
        self.barcode_locator = BarcodeLocator()
        
        self.error_correction_enabled = error_correction
        if error_correction:
            self.error_corrector = ErrorCorrection(ec_level)
        
        self.auto_correct = auto_correct
        self.results: List[Dict[str, Any]] = []
    
    def scan_directory(self,
                       directory: str,
                       recursive: bool = False,
                       barcode_type: str = 'auto') -> List[Dict[str, Any]]:
        validate_directory(directory)
        
        self.results = []
        
        image_files = self._find_image_files(directory, recursive)
        
        if not image_files:
            print(f"[警告] 在目录中未找到支持的图像文件: {directory}")
            return []
        
        print(f"[INFO] 找到 {len(image_files)} 个图像文件")
        
        for idx, image_path in enumerate(image_files):
            print(f"[进度] 处理 {idx + 1}/{len(image_files)}: {os.path.basename(image_path)}")
            
            result = self._process_single_image(image_path, barcode_type)
            result['index'] = idx
            result['file_path'] = image_path
            result['file_name'] = os.path.basename(image_path)
            result['processed_at'] = datetime.now().isoformat()
            
            self.results.append(result)
        
        return self.results
    
    def _find_image_files(self, directory: str, recursive: bool) -> List[str]:
        image_files = []
        
        if recursive:
            for root, dirs, files in os.walk(directory):
                for file in files:
                    if file.lower().endswith(self.SUPPORTED_FORMATS):
                        image_files.append(os.path.join(root, file))
        else:
            for file in os.listdir(directory):
                if file.lower().endswith(self.SUPPORTED_FORMATS):
                    image_files.append(os.path.join(directory, file))
        
        return sorted(image_files)
    
    def _process_single_image(self, 
                               image_path: str, 
                               barcode_type: str) -> Dict[str, Any]:
        result = {
            'success': False,
            'error': None,
            'barcode_type': None,
            'decoded_data': None,
            'binary_data': None,
            'module_size': None,
            'confidence': None,
            'corrections_applied': 0,
            'preprocessing_steps': []
        }
        
        try:
            img_array = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if image is None:
                result['error'] = f"无法读取图像: {image_path}"
                return result
            
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            processed_image = image.copy()
            preprocessing_steps = []
            
            if self.auto_correct:
                processed_image, correction_result = self.image_corrector.auto_correct(processed_image)
                if correction_result['rotation_corrected']:
                    preprocessing_steps.append(f"rotation_corrected:{correction_result['rotation_angle']:.2f}deg")
                if correction_result['perspective_corrected']:
                    preprocessing_steps.append("perspective_corrected")
            
            result['preprocessing_steps'] = preprocessing_steps
            
            if barcode_type in ['auto', 'planar']:
                planar_result = self._try_planar_recognition(processed_image)
                if planar_result and planar_result.get('success', False):
                    result.update(planar_result)
                    result['barcode_type'] = 'planar'
                    return result
            
            if barcode_type in ['auto', 'stereo']:
                stereo_result = self._try_stereo_recognition(processed_image)
                if stereo_result and stereo_result.get('success', False):
                    result.update(stereo_result)
                    result['barcode_type'] = 'stereo'
                    return result
            
            result['error'] = "无法识别任何类型的条码"
            
        except Exception as e:
            result['error'] = str(e)
        
        return result
    
    def _try_planar_recognition(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        try:
            is_color = len(image.shape) == 3 and image.shape[2] == 3
            
            if is_color:
                r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
                if np.all(r == g) and np.all(g == b):
                    is_color = False
            
            if is_color:
                result = self.planar_recognizer.recognize_color_3d(image)
            else:
                if len(image.shape) == 3:
                    import cv2
                    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                else:
                    gray_image = image
                result = self.planar_recognizer.recognize_gray_3d(gray_image)
            
            if result and result.get('decoded_data'):
                decoded_data = result['decoded_data'].rstrip('\x00')
                
                corrections = 0
                if self.error_correction_enabled and decoded_data:
                    try:
                        binary_data = result.get('binary_data', '')
                        if binary_data:
                            byte_data = binary_to_bytes(binary_data)
                            decoded, corrections = self.error_corrector.decode(byte_data)
                            if corrections > 0:
                                print(f"[纠错] 自动修复了 {corrections} 个错误")
                    except:
                        pass
                
                return {
                    'success': True,
                    'decoded_data': decoded_data,
                    'binary_data': result.get('binary_data'),
                    'module_size': result.get('module_size'),
                    'confidence': result.get('confidence', 1.0),
                    'corrections_applied': corrections,
                    'gray_levels': result.get('gray_levels'),
                    'hue_bins': result.get('hue_bins'),
                    'sat_bins': result.get('sat_bins'),
                    'val_bins': result.get('val_bins'),
                    'is_color': is_color
                }
        except Exception:
            pass
        
        return None
    
    def _try_stereo_recognition(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        try:
            if len(image.shape) == 3:
                import cv2
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            result = self.stereo_recognizer.recognize_stereoscopic_3d(gray, gray)
            
            if result and result.get('decoded_data'):
                decoded_data = result['decoded_data'].rstrip('\x00')
                
                corrections = 0
                if self.error_correction_enabled and decoded_data:
                    try:
                        binary_data = result.get('binary_data', '')
                        if binary_data:
                            byte_data = binary_to_bytes(binary_data)
                            decoded, corrections = self.error_corrector.decode(byte_data)
                            if corrections > 0:
                                print(f"[纠错] 自动修复了 {corrections} 个错误")
                    except:
                        pass
                
                return {
                    'success': True,
                    'decoded_data': decoded_data,
                    'binary_data': result.get('binary_data'),
                    'module_size': result.get('module_size'),
                    'confidence': result.get('confidence', 0.5),
                    'corrections_applied': corrections,
                    'depth_levels': result.get('depth_levels')
                }
        except Exception:
            pass
        
        return None
    
    def export_to_json(self, output_path: str) -> bool:
        if not self.results:
            print("[警告] 没有结果可导出")
            return False
        
        try:
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            export_data = {
                'export_time': datetime.now().isoformat(),
                'total_images': len(self.results),
                'successful_count': sum(1 for r in self.results if r.get('success', False)),
                'results': self.results
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)
            
            print(f"[OK] 结果已导出到: {output_path}")
            return True
            
        except Exception as e:
            print(f"[错误] 导出失败: {e}")
            return False
    
    def export_to_csv(self, output_path: str) -> bool:
        if not self.results:
            print("[警告] 没有结果可导出")
            return False
        
        try:
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            fieldnames = [
                'index', 'file_name', 'file_path', 'success', 'error',
                'barcode_type', 'decoded_data', 'module_size',
                'confidence', 'corrections_applied', 'preprocessing_steps',
                'processed_at'
            ]
            
            with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                
                for result in self.results:
                    row = {
                        'index': result.get('index', ''),
                        'file_name': result.get('file_name', ''),
                        'file_path': result.get('file_path', ''),
                        'success': '是' if result.get('success', False) else '否',
                        'error': result.get('error', ''),
                        'barcode_type': result.get('barcode_type', ''),
                        'decoded_data': result.get('decoded_data', ''),
                        'module_size': result.get('module_size', ''),
                        'confidence': result.get('confidence', ''),
                        'corrections_applied': result.get('corrections_applied', 0),
                        'preprocessing_steps': '; '.join(result.get('preprocessing_steps', [])),
                        'processed_at': result.get('processed_at', '')
                    }
                    writer.writerow(row)
            
            print(f"[OK] 结果已导出到: {output_path}")
            return True
            
        except Exception as e:
            print(f"[错误] 导出失败: {e}")
            return False
    
    def get_summary(self) -> Dict[str, Any]:
        if not self.results:
            return {'message': '没有处理结果'}
        
        total = len(self.results)
        successful = sum(1 for r in self.results if r.get('success', False))
        failed = total - successful
        
        barcode_types = {}
        for r in self.results:
            if r.get('success', False):
                bt = r.get('barcode_type', 'unknown')
                barcode_types[bt] = barcode_types.get(bt, 0) + 1
        
        total_corrections = sum(r.get('corrections_applied', 0) for r in self.results)
        
        return {
            'total_images': total,
            'successful': successful,
            'failed': failed,
            'success_rate': f"{(successful/total*100):.1f}%" if total > 0 else "N/A",
            'barcode_types': barcode_types,
            'total_corrections': total_corrections
        }


class BatchGenerator:
    def __init__(self,
                 module_size: int = Config.MODULE_SIZE,
                 quiet_zone: int = Config.QUIET_ZONE,
                 gray_levels: int = Config.GRAY_LEVELS,
                 error_correction: bool = True,
                 ec_level: str = 'M'):
        
        self.module_size = module_size
        self.quiet_zone = quiet_zone
        self.gray_levels = gray_levels
        
        self.planar_generator = Planar3DBarcode(
            module_size=module_size,
            quiet_zone=quiet_zone,
            gray_levels=gray_levels
        )
        self.stereo_generator = Stereoscopic3DBarcode()
        
        self.error_correction_enabled = error_correction
        if error_correction:
            self.error_corrector = ErrorCorrection(ec_level)
        
        self.generated: List[Dict[str, Any]] = []
    
    def generate_batch(self,
                       data_list: List[str],
                       output_directory: str,
                       barcode_type: str = 'gray',
                       prefix: str = 'barcode') -> List[Dict[str, Any]]:
        if not os.path.exists(output_directory):
            os.makedirs(output_directory)
        
        self.generated = []
        
        for idx, data in enumerate(data_list):
            print(f"[进度] 生成 {idx + 1}/{len(data_list)}: {data[:20]}{'...' if len(data) > 20 else ''}")
            
            result = self._generate_single(data, barcode_type)
            
            if result.get('success', False):
                filename = f"{prefix}_{idx:04d}.png"
                filepath = os.path.join(output_directory, filename)
                
                try:
                    import cv2
                    if barcode_type == 'stereo':
                        img_to_save = cv2.cvtColor(result['intensity_map'], cv2.COLOR_RGB2BGR)
                    else:
                        if len(result['image'].shape) == 3:
                            img_to_save = cv2.cvtColor(result['image'], cv2.COLOR_RGB2BGR)
                        else:
                            img_to_save = result['image']
                    
                    retval, buffer = cv2.imencode('.png', img_to_save)
                    if retval:
                        with open(filepath, 'wb') as f:
                            f.write(buffer)
                    
                    result['index'] = idx
                    result['file_path'] = filepath
                    result['file_name'] = filename
                    result['original_data'] = data
                    
                    self.generated.append(result)
                    
                except Exception as e:
                    print(f"[错误] 保存失败: {e}")
        
        return self.generated
    
    def _generate_single(self, data: str, barcode_type: str) -> Dict[str, Any]:
        result = {
            'success': False,
            'error': None,
            'type': barcode_type
        }
        
        try:
            if self.error_correction_enabled:
                try:
                    byte_data = data.encode('utf-8')
                    encoded = self.error_corrector.encode(byte_data)
                    data = encoded.decode('latin-1')
                except:
                    pass
            
            if barcode_type == 'gray':
                image = self.planar_generator.encode_gray_3d(data)
                result['image'] = image
                result['success'] = True
                
            elif barcode_type == 'color':
                image = self.planar_generator.encode_color_3d(data)
                result['image'] = image
                result['success'] = True
                
            elif barcode_type == 'stereo':
                intensity, depth, point_cloud = self.stereo_generator.encode_stereoscopic_3d(data)
                result['intensity_map'] = intensity
                result['depth_map'] = depth
                result['point_cloud'] = point_cloud
                result['success'] = True
            
            else:
                result['error'] = f"不支持的条码类型: {barcode_type}"
        
        except Exception as e:
            result['error'] = str(e)
        
        return result
    
    def export_manifest(self, output_path: str) -> bool:
        if not self.generated:
            print("[警告] 没有生成的条码可导出清单")
            return False
        
        try:
            manifest = {
                'generated_time': datetime.now().isoformat(),
                'total_count': len(self.generated),
                'barcodes': self.generated
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            
            print(f"[OK] 清单已导出到: {output_path}")
            return True
            
        except Exception as e:
            print(f"[错误] 导出清单失败: {e}")
            return False
