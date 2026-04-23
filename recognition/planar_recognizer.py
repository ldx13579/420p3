import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils import binary_to_text, extract_from_module_grid

try:
    from error_correction import ErrorCorrection, binary_to_bytes, bytes_to_binary
    EC_AVAILABLE = True
except ImportError:
    EC_AVAILABLE = False


class PlanarRecognizer:
    EC_LEVELS = {
        'L': 7,
        'M': 10,
        'Q': 13,
        'H': 17
    }
    
    def __init__(self,
                 module_size: int = Config.MODULE_SIZE,
                 quiet_zone: int = Config.QUIET_ZONE,
                 gray_levels: int = Config.GRAY_LEVELS,
                 error_correction: bool = True):
        self.module_size = module_size
        self.quiet_zone = quiet_zone
        self.gray_levels = gray_levels
        self.error_correction_enabled = error_correction and EC_AVAILABLE
        self.decoding_history: Dict[str, Any] = {}
    
    def recognize_gray_3d(self,
                           image: np.ndarray,
                           is_preprocessed: bool = False) -> Dict[str, Any]:
        self.decoding_history = {}
        self.decoding_history['input'] = image.copy()
        
        if len(image.shape) == 3:
            gray = self._rgb_to_gray(image)
        else:
            gray = image.copy()
        
        self.decoding_history['grayscale'] = gray
        
        if not is_preprocessed:
            from preprocessing.image_preprocessor import ImagePreprocessor
            preprocessor = ImagePreprocessor()
            preprocessed = preprocessor.preprocess(gray, is_color=False)
            denoised = preprocessed['denoised']
            enhanced = preprocessed['enhanced']
            self.decoding_history['denoised'] = denoised
            self.decoding_history['enhanced'] = enhanced
        else:
            denoised = gray
            enhanced = gray
        
        module_size = self._estimate_module_size(gray)
        self.decoding_history['estimated_module_size'] = module_size
        
        grid = self._extract_grid(gray, module_size)
        self.decoding_history['extracted_grid'] = grid
        
        finder_patterns = self._detect_finder_patterns(grid)
        self.decoding_history['finder_patterns'] = finder_patterns
        
        if len(finder_patterns) >= 3:
            grid = self._align_grid(grid, finder_patterns)
            self.decoding_history['aligned_grid'] = grid
        
        format_info = self._decode_format_info(grid)
        self.decoding_history['format_info'] = format_info
        
        detected_gray_levels = format_info.get('gray_levels', self.gray_levels)
        self.decoding_history['detected_gray_levels'] = detected_gray_levels
        
        ec_enabled = format_info.get('error_correction_enabled', False)
        ec_level = format_info.get('error_correction_level', 'M')
        self.decoding_history['error_correction_enabled'] = ec_enabled
        self.decoding_history['error_correction_level'] = ec_level
        
        data_modules = self._extract_data_modules(grid, detected_gray_levels)
        self.decoding_history['data_modules'] = data_modules
        
        binary_data = self._gray_to_binary(data_modules, detected_gray_levels)
        self.decoding_history['binary_data'] = binary_data
        
        decoded_text = binary_to_text(binary_data)
        self.decoding_history['decoded_text'] = decoded_text
        
        corrections_applied = 0
        
        if self.error_correction_enabled and ec_enabled and EC_AVAILABLE:
            try:
                ec = ErrorCorrection(ec_level=ec_level)
                nsym = ec.nsym
                
                data_bytes = binary_to_bytes(binary_data)
                
                expected_length = len(data_bytes)
                for i in range(len(data_bytes) - nsym, -1, -1):
                    if i + nsym > len(data_bytes):
                        continue
                    
                    candidate_bytes = data_bytes[:i + nsym]
                    decoded_bytes, num_errors = ec.decode(candidate_bytes)
                    
                    if num_errors >= 0 and len(decoded_bytes) >= 2:
                        data_length = int.from_bytes(decoded_bytes[:2], byteorder='big')
                        
                        if data_length > 0 and data_length <= len(decoded_bytes) - 2:
                            actual_data = decoded_bytes[2:2 + data_length]
                            decoded_text = actual_data.decode('utf-8', errors='ignore')
                            corrections_applied = num_errors
                            self.decoding_history['error_correction_applied'] = num_errors
                            self.decoding_history['error_corrected_data'] = decoded_text
                            break
            except Exception as e:
                self.decoding_history['error_correction_error'] = str(e)
        
        return {
            'decoded_data': decoded_text,
            'binary_data': binary_data,
            'module_size': module_size,
            'gray_levels': detected_gray_levels,
            'finder_patterns': finder_patterns,
            'grid': grid,
            'error_correction_enabled': ec_enabled,
            'error_correction_level': ec_level,
            'corrections_applied': corrections_applied,
            'history': self.decoding_history
        }
    
    def recognize_color_3d(self,
                            image: np.ndarray,
                            is_preprocessed: bool = False,
                            hue_bins: int = Config.HSV_HUE_BINS,
                            sat_bins: int = Config.HSV_SAT_BINS,
                            val_bins: int = Config.HSV_VAL_BINS) -> Dict[str, Any]:
        self.decoding_history = {}
        self.decoding_history['input'] = image.copy()
        
        if len(image.shape) != 3:
            raise ValueError("Color barcode requires 3-channel RGB image")
        
        hsv = self._rgb_to_hsv(image)
        self.decoding_history['hsv'] = hsv
        
        if not is_preprocessed:
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            from preprocessing.image_preprocessor import ImagePreprocessor
            preprocessor = ImagePreprocessor()
            
            h_denoised = preprocessor.denoise(h, method='median')
            s_denoised = preprocessor.denoise(s, method='median')
            v_denoised = preprocessor.denoise(v, method='median')
            
            hsv_denoised = np.stack([h_denoised, s_denoised, v_denoised], axis=-1)
            self.decoding_history['hsv_denoised'] = hsv_denoised
        else:
            hsv_denoised = hsv
        
        module_size = self._estimate_module_size_color(hsv_denoised)
        self.decoding_history['estimated_module_size'] = module_size
        
        h_grid = self._extract_grid_single(hsv_denoised[..., 0], module_size)
        s_grid = self._extract_grid_single(hsv_denoised[..., 1], module_size)
        v_grid = self._extract_grid_single(hsv_denoised[..., 2], module_size)
        
        self.decoding_history['h_grid'] = h_grid
        self.decoding_history['s_grid'] = s_grid
        self.decoding_history['v_grid'] = v_grid
        
        combined_grid = np.stack([h_grid, s_grid, v_grid], axis=-1)
        self.decoding_history['combined_grid'] = combined_grid
        
        color_finder_patterns = self._detect_color_finder_patterns(combined_grid)
        self.decoding_history['color_finder_patterns'] = color_finder_patterns
        
        format_info = self._decode_color_format_info(combined_grid)
        self.decoding_history['color_format_info'] = format_info
        
        detected_hue_bins = format_info.get('hue_bins', hue_bins)
        detected_sat_bins = format_info.get('sat_bins', sat_bins)
        detected_val_bins = format_info.get('val_bins', val_bins)
        
        ec_enabled = format_info.get('error_correction_enabled', False)
        ec_level = format_info.get('error_correction_level', 'M')
        self.decoding_history['error_correction_enabled'] = ec_enabled
        self.decoding_history['error_correction_level'] = ec_level
        
        data_modules = self._extract_color_data_modules(
            combined_grid, detected_hue_bins, detected_sat_bins, detected_val_bins
        )
        self.decoding_history['color_data_modules'] = data_modules
        
        binary_data = self._color_to_binary(
            data_modules, detected_hue_bins, detected_sat_bins, detected_val_bins
        )
        self.decoding_history['binary_data'] = binary_data
        
        decoded_text = binary_to_text(binary_data)
        self.decoding_history['decoded_text'] = decoded_text
        
        corrections_applied = 0
        
        if self.error_correction_enabled and ec_enabled and EC_AVAILABLE:
            try:
                ec = ErrorCorrection(ec_level=ec_level)
                nsym = ec.nsym
                
                data_bytes = binary_to_bytes(binary_data)
                
                for i in range(len(data_bytes) - nsym, -1, -1):
                    if i + nsym > len(data_bytes):
                        continue
                    
                    candidate_bytes = data_bytes[:i + nsym]
                    decoded_bytes, num_errors = ec.decode(candidate_bytes)
                    
                    if num_errors >= 0 and len(decoded_bytes) >= 2:
                        data_length = int.from_bytes(decoded_bytes[:2], byteorder='big')
                        
                        if data_length > 0 and data_length <= len(decoded_bytes) - 2:
                            actual_data = decoded_bytes[2:2 + data_length]
                            decoded_text = actual_data.decode('utf-8', errors='ignore')
                            corrections_applied = num_errors
                            self.decoding_history['error_correction_applied'] = num_errors
                            self.decoding_history['error_corrected_data'] = decoded_text
                            break
            except Exception as e:
                self.decoding_history['error_correction_error'] = str(e)
        
        return {
            'decoded_data': decoded_text,
            'binary_data': binary_data,
            'module_size': module_size,
            'hue_bins': detected_hue_bins,
            'sat_bins': detected_sat_bins,
            'val_bins': detected_val_bins,
            'finder_patterns': color_finder_patterns,
            'grid': combined_grid,
            'error_correction_enabled': ec_enabled,
            'error_correction_level': ec_level,
            'corrections_applied': corrections_applied,
            'history': self.decoding_history
        }
    
    def _rgb_to_gray(self, rgb_image: np.ndarray) -> np.ndarray:
        gray = 0.299 * rgb_image[..., 0] + 0.587 * rgb_image[..., 1] + 0.114 * rgb_image[..., 2]
        return gray.astype(np.uint8)
    
    def _rgb_to_hsv(self, rgb_image: np.ndarray) -> np.ndarray:
        import cv2
        return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    
    def _estimate_module_size(self, image: np.ndarray) -> int:
        import cv2
        
        if len(image.shape) == 3:
            gray = self._rgb_to_gray(image)
        else:
            gray = image
        
        h, w = gray.shape
        
        if h <= 10 or w <= 10:
            return self.module_size
        
        gradients = np.gradient(gray.astype(np.float64))
        grad_magnitude = np.sqrt(gradients[0]**2 + gradients[1]**2)
        
        row_means = np.mean(grad_magnitude, axis=1)
        col_means = np.mean(grad_magnitude, axis=0)
        
        row_peaks = self._find_peaks(row_means, min_distance=5)
        col_peaks = self._find_peaks(col_means, min_distance=5)
        
        row_module_size = self.module_size
        col_module_size = self.module_size
        
        if len(row_peaks) >= 3:
            row_distances = np.diff(row_peaks)
            valid_distances = [d for d in row_distances if d >= 5 and d <= min(h, w) // 3]
            if len(valid_distances) > 0:
                row_module_size = int(np.median(valid_distances))
        
        if len(col_peaks) >= 3:
            col_distances = np.diff(col_peaks)
            valid_distances = [d for d in col_distances if d >= 5 and d <= min(h, w) // 3]
            if len(valid_distances) > 0:
                col_module_size = int(np.median(valid_distances))
        
        gradient_estimate = (row_module_size + col_module_size) // 2
        
        def get_divisors(n):
            divisors = []
            for i in range(5, min(n // 3 + 1, 50)):
                if n % i == 0:
                    divisors.append(i)
            return divisors
        
        h_divisors = get_divisors(h)
        w_divisors = get_divisors(w)
        common_divisors = [d for d in h_divisors if d in w_divisors]
        
        valid_candidates = []
        for candidate in common_divisors:
            total_modules = h // candidate
            grid_size = total_modules - 2 * self.quiet_zone
            if grid_size >= 7:
                valid_candidates.append(candidate)
        
        if not valid_candidates:
            for candidate in range(5, min(h, w) // 3):
                total_modules_h = h // candidate
                total_modules_w = w // candidate
                grid_size_h = total_modules_h - 2 * self.quiet_zone
                grid_size_w = total_modules_w - 2 * self.quiet_zone
                if grid_size_h >= 7 and grid_size_w >= 7:
                    remainder_h = h % candidate
                    remainder_w = w % candidate
                    if remainder_h < candidate // 2 and remainder_w < candidate // 2:
                        valid_candidates.append(candidate)
        
        if len(valid_candidates) == 1:
            return valid_candidates[0]
        elif len(valid_candidates) > 1:
            best_candidate = min(valid_candidates, key=lambda x: (abs(x - gradient_estimate), -x))
            return best_candidate
        
        if gradient_estimate < 5 or gradient_estimate > min(h, w) // 4:
            edges = cv2.Canny(gray, 50, 150)
            
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                                   minLineLength=20, maxLineGap=10)
            
            if lines is not None and len(lines) >= 4:
                horizontal_lines = []
                vertical_lines = []
                
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                    
                    if abs(angle) < 20 or abs(angle) > 160:
                        vertical_lines.append((x1 + x2) / 2)
                    elif abs(angle - 90) < 20 or abs(angle + 90) < 20:
                        horizontal_lines.append((y1 + y2) / 2)
                
                if len(horizontal_lines) >= 3:
                    horizontal_lines.sort()
                    h_distances = np.diff(horizontal_lines)
                    valid_h = [d for d in h_distances if d > 5 and d < min(h, w) // 3]
                    if len(valid_h) > 0:
                        h_size = int(np.median(valid_h))
                        if h_size > 5:
                            gradient_estimate = h_size
                
                if len(vertical_lines) >= 3:
                    vertical_lines.sort()
                    v_distances = np.diff(vertical_lines)
                    valid_v = [d for d in v_distances if d > 5 and d < min(h, w) // 3]
                    if len(valid_v) > 0:
                        v_size = int(np.median(valid_v))
                        if v_size > 5:
                            gradient_estimate = (gradient_estimate + v_size) // 2
        
        if gradient_estimate < 5:
            gradient_estimate = self.module_size
        elif gradient_estimate > min(h, w) // 3:
            gradient_estimate = self.module_size
        
        return gradient_estimate
    
    def _find_peaks(self, signal: np.ndarray, min_distance: int = 5) -> List[int]:
        peaks = []
        for i in range(1, len(signal) - 1):
            if signal[i] > signal[i-1] and signal[i] > signal[i+1]:
                if not peaks or i - peaks[-1] >= min_distance:
                    peaks.append(i)
        return peaks
    
    def _estimate_module_size_color(self, hsv_image: np.ndarray) -> int:
        v_channel = hsv_image[..., 2]
        return self._estimate_module_size(v_channel)
    
    def _extract_grid(self, image: np.ndarray, module_size: int) -> np.ndarray:
        h, w = image.shape
        
        quiet_pixels = self.quiet_zone * module_size
        if quiet_pixels > 0 and h > 2 * quiet_pixels and w > 2 * quiet_pixels:
            image = image[quiet_pixels:-quiet_pixels, quiet_pixels:-quiet_pixels]
            h, w = image.shape
        
        grid_h = h // module_size
        grid_w = w // module_size
        
        grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
        
        for i in range(grid_h):
            for j in range(grid_w):
                y_start = i * module_size
                y_end = y_start + module_size
                x_start = j * module_size
                x_end = x_start + module_size
                
                module = image[y_start:y_end, x_start:x_end]
                grid[i, j] = int(np.mean(module))
        
        return grid
    
    def _extract_grid_single(self, channel: np.ndarray, module_size: int) -> np.ndarray:
        h, w = channel.shape
        
        quiet_pixels = self.quiet_zone * module_size
        if quiet_pixels > 0 and h > 2 * quiet_pixels and w > 2 * quiet_pixels:
            channel = channel[quiet_pixels:-quiet_pixels, quiet_pixels:-quiet_pixels]
            h, w = channel.shape
        
        grid_h = h // module_size
        grid_w = w // module_size
        
        grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
        
        for i in range(grid_h):
            for j in range(grid_w):
                y = i * module_size + module_size // 2
                x = j * module_size + module_size // 2
                if y < h and x < w:
                    grid[i, j] = int(channel[y, x])
        
        return grid
    
    def _detect_finder_patterns(self, grid: np.ndarray) -> List[Tuple[int, int]]:
        patterns = []
        h, w = grid.shape
        
        expected_pattern = np.array([
            [255, 0, 255],
            [0, 128, 0],
            [255, 0, 255]
        ], dtype=np.uint8)
        
        for i in range(h - 2):
            for j in range(w - 2):
                region = grid[i:i+3, j:j+3]
                
                similarity = np.mean(np.abs(region.astype(np.int16) - expected_pattern.astype(np.int16)))
                
                if similarity < 50:
                    patterns.append((i + 1, j + 1))
        
        return patterns
    
    def _detect_color_finder_patterns(self, grid: np.ndarray) -> List[Tuple[int, int]]:
        patterns = []
        h, w = grid.shape[:2]
        
        for i in range(h - 2):
            for j in range(w - 2):
                region = grid[i:i+3, j:j+3]
                
                corner_hues = [
                    int(region[0, 0, 0]),
                    int(region[0, 2, 0]),
                    int(region[2, 0, 0]),
                    int(region[2, 2, 0])
                ]
                
                center_hue = int(region[1, 1, 0])
                
                if all(abs(h - 0) < 20 for h in corner_hues) and abs(center_hue - 60) < 20:
                    patterns.append((i + 1, j + 1))
        
        return patterns
    
    def _align_grid(self, grid: np.ndarray, patterns: List[Tuple[int, int]]) -> np.ndarray:
        if len(patterns) < 3:
            return grid
        
        h, w = grid.shape
        
        top_left = min(patterns, key=lambda p: p[0] + p[1])
        top_right = min(patterns, key=lambda p: p[0] - p[1])
        bottom_left = min(patterns, key=lambda p: -p[0] + p[1])
        
        return grid
    
    def _decode_format_info(self, grid: np.ndarray) -> Dict[str, Any]:
        h, w = grid.shape
        
        format_info = {
            'gray_levels': self.gray_levels,
            'mode': 'gray',
            'error_correction_enabled': False,
            'error_correction_level': 'M'
        }
        
        if h > 3 and w > 3:
            format_region = grid[3, 0:2]
            if len(format_region) >= 1:
                format_value = int(format_region[0])
                
                level_idx = (format_value >> 4) & 0x3
                ec_level_idx = (format_value >> 1) & 0x7
                ec_enabled = (format_value & 0x1) == 1
                
                possible_levels = 2 ** (level_idx + 1)
                if possible_levels in [4, 8, 16, 32, 64]:
                    format_info['gray_levels'] = possible_levels
                
                format_info['error_correction_enabled'] = ec_enabled
                
                ec_levels_list = list(self.EC_LEVELS.keys())
                if 0 <= ec_level_idx < len(ec_levels_list):
                    format_info['error_correction_level'] = ec_levels_list[ec_level_idx]
        
        return format_info
    
    def _decode_color_format_info(self, grid: np.ndarray) -> Dict[str, Any]:
        format_info = {
            'hue_bins': Config.HSV_HUE_BINS,
            'sat_bins': Config.HSV_SAT_BINS,
            'val_bins': Config.HSV_VAL_BINS,
            'mode': 'color',
            'error_correction_enabled': False,
            'error_correction_level': 'M'
        }
        
        h, w = grid.shape[:2]
        
        if h > 3 and w > 3:
            format_h1 = int(grid[3, 0, 0])
            format_h2 = int(grid[0, 3, 0])
            
            format_value = format_h1 if format_h1 == format_h2 else format_h1
            
            h_idx = (format_value >> 5) & 0x3
            s_idx = (format_value >> 3) & 0x3
            v_idx = (format_value >> 1) & 0x3
            ec_enabled = (format_value & 0x1) == 1
            
            format_info['hue_bins'] = 2 ** (h_idx + 1)
            format_info['sat_bins'] = 2 ** (s_idx + 1)
            format_info['val_bins'] = 2 ** (v_idx + 1)
            format_info['error_correction_enabled'] = ec_enabled
            
            checksum = (h_idx + s_idx + v_idx) % 16
        
        return format_info
    
    def _extract_data_modules(self, grid: np.ndarray, gray_levels: int) -> np.ndarray:
        h, w = grid.shape
        data_modules = []
        
        reserved = set()
        for i in range(3):
            for j in range(3):
                reserved.add((i, j))
                reserved.add((i, w - 1 - j))
                reserved.add((h - 1 - i, j))
        
        reserved.add((3, 0))
        reserved.add((3, 1))
        reserved.add((0, 3))
        reserved.add((1, 3))
        
        mid_row, mid_col = h // 2 - 1, w // 2 - 1
        if mid_row > 3 and mid_col > 3:
            for i in range(3):
                for j in range(3):
                    reserved.add((mid_row + i, mid_col + j))
        
        for i in range(h):
            for j in range(w):
                if (i, j) not in reserved:
                    data_modules.append(grid[i, j])
        
        return np.array(data_modules, dtype=np.uint8)
    
    def _extract_color_data_modules(self,
                                     grid: np.ndarray,
                                     hue_bins: int,
                                     sat_bins: int,
                                     val_bins: int) -> np.ndarray:
        h, w = grid.shape[:2]
        data_modules = []
        
        reserved = set()
        for i in range(3):
            for j in range(3):
                reserved.add((i, j))
                reserved.add((i, w - 1 - j))
                reserved.add((h - 1 - i, j))
        
        reserved.add((3, 0))
        reserved.add((3, 1))
        reserved.add((0, 3))
        reserved.add((1, 3))
        
        mid_row, mid_col = h // 2 - 1, w // 2 - 1
        if mid_row > 3 and mid_col > 3:
            for i in range(3):
                for j in range(3):
                    reserved.add((mid_row + i, mid_col + j))
        
        for i in range(h):
            for j in range(w):
                if (i, j) not in reserved:
                    h_val = grid[i, j, 0]
                    s_val = grid[i, j, 1]
                    v_val = grid[i, j, 2]
                    data_modules.append((h_val, s_val, v_val))
        
        return np.array(data_modules, dtype=np.uint8)
    
    def _gray_to_binary(self, data_modules: np.ndarray, gray_levels: int) -> str:
        bits_per_module = int(np.log2(gray_levels))
        binary_str = ''
        
        for value in data_modules:
            level = int((value / 255.0) * (gray_levels - 1) + 0.5)
            level = max(0, min(level, gray_levels - 1))
            binary_str += format(level, f'0{bits_per_module}b')
        
        return binary_str
    
    def _color_to_binary(self,
                         data_modules: np.ndarray,
                         hue_bins: int,
                         sat_bins: int,
                         val_bins: int) -> str:
        hue_bits = int(np.log2(hue_bins))
        sat_bits = int(np.log2(sat_bins))
        val_bits = int(np.log2(val_bins))
        
        binary_str = ''
        
        for h_val, s_val, v_val in data_modules:
            h_val_int = int(h_val)
            s_val_int = int(s_val)
            v_val_int = int(v_val)
            
            if hue_bins > 1:
                h_level = int((h_val_int / 179.0) * (hue_bins - 1) + 0.5)
            else:
                h_level = 0
            h_level = max(0, min(h_level, hue_bins - 1))
            
            if sat_bins > 1:
                s_clamped = max(64, s_val_int)
                s_level = int(((s_clamped - 64) / 191.0) * (sat_bins - 1) + 0.5)
            else:
                s_level = 0
            s_level = max(0, min(s_level, sat_bins - 1))
            
            if val_bins > 1:
                v_clamped = max(64, v_val_int)
                v_level = int(((v_clamped - 64) / 191.0) * (val_bins - 1) + 0.5)
            else:
                v_level = 0
            v_level = max(0, min(v_level, val_bins - 1))
            
            binary_str += format(h_level, f'0{hue_bits}b')
            binary_str += format(s_level, f'0{sat_bits}b')
            binary_str += format(v_level, f'0{val_bits}b')
        
        return binary_str
