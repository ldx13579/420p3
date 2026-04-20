import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils import binary_to_text


class StereoscopicRecognizer:
    def __init__(self,
                 module_size: int = Config.MODULE_SIZE,
                 quiet_zone: int = Config.QUIET_ZONE,
                 depth_levels: int = 16,
                 micro_nano_noise_std: float = Config.MICRO_NANO_NOISE_STD):
        self.module_size = module_size
        self.quiet_zone = quiet_zone
        self.depth_levels = depth_levels
        self.micro_nano_noise_std = micro_nano_noise_std
        self.decoding_history: Dict[str, Any] = {}
    
    def recognize_stereoscopic_3d(self,
                                    intensity_image: np.ndarray,
                                    depth_image: Optional[np.ndarray] = None,
                                    point_cloud: Optional[np.ndarray] = None) -> Dict[str, Any]:
        import cv2
        
        self.decoding_history = {}
        self.decoding_history['input_intensity'] = intensity_image.copy()
        
        if depth_image is not None:
            self.decoding_history['input_depth'] = depth_image.copy()
        
        if point_cloud is not None:
            self.decoding_history['point_cloud'] = point_cloud.copy()
        
        if depth_image is None and point_cloud is not None:
            depth_image = self._point_cloud_to_depth(point_cloud, intensity_image.shape[:2])
            self.decoding_history['reconstructed_depth'] = depth_image
        
        if depth_image is None:
            depth_image = self._estimate_depth_from_intensity(intensity_image)
            self.decoding_history['estimated_depth'] = depth_image
        
        if len(intensity_image.shape) == 3:
            intensity_gray = cv2.cvtColor(intensity_image, cv2.COLOR_RGB2GRAY)
        else:
            intensity_gray = intensity_image
        
        if len(depth_image.shape) == 3:
            depth_gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            depth_gray = depth_image
        
        module_size = self._estimate_module_size_stereo(intensity_gray, depth_gray)
        self.decoding_history['estimated_module_size'] = module_size
        
        intensity_grid = self._extract_grid_stereo(intensity_gray, module_size)
        depth_grid = self._extract_grid_stereo(depth_gray, module_size)
        
        self.decoding_history['intensity_grid'] = intensity_grid
        self.decoding_history['depth_grid'] = depth_grid
        
        finder_patterns = self._detect_3d_finder_patterns(intensity_grid, depth_grid)
        self.decoding_history['3d_finder_patterns'] = finder_patterns
        
        format_info = self._decode_3d_format_info(intensity_grid, depth_grid)
        self.decoding_history['3d_format_info'] = format_info
        
        detected_depth_levels = format_info.get('depth_levels', self.depth_levels)
        self.decoding_history['detected_depth_levels'] = detected_depth_levels
        
        data_modules = self._extract_3d_data_modules(intensity_grid, depth_grid, detected_depth_levels)
        self.decoding_history['3d_data_modules'] = data_modules
        
        binary_data = self._3d_to_binary(data_modules, detected_depth_levels)
        self.decoding_history['binary_data'] = binary_data
        
        decoded_text = binary_to_text(binary_data)
        self.decoding_history['decoded_text'] = decoded_text
        
        confidence = self._calculate_confidence(data_modules, detected_depth_levels)
        self.decoding_history['confidence'] = confidence
        
        return {
            'decoded_data': decoded_text,
            'binary_data': binary_data,
            'module_size': module_size,
            'depth_levels': detected_depth_levels,
            'confidence': confidence,
            'finder_patterns': finder_patterns,
            'intensity_grid': intensity_grid,
            'depth_grid': depth_grid,
            'history': self.decoding_history
        }
    
    def _point_cloud_to_depth(self, 
                                point_cloud: np.ndarray,
                                target_shape: Tuple[int, int]) -> np.ndarray:
        h, w = target_shape
        depth_map = np.zeros((h, w), dtype=np.uint8)
        
        if len(point_cloud.shape) == 2 and point_cloud.shape[1] >= 3:
            x_coords = point_cloud[:, 0].astype(np.int32)
            y_coords = point_cloud[:, 1].astype(np.int32)
            z_values = point_cloud[:, 2]
            
            x_coords = np.clip(x_coords, 0, w - 1)
            y_coords = np.clip(y_coords, 0, h - 1)
            
            depth_map[y_coords, x_coords] = z_values.astype(np.uint8)
        
        return depth_map
    
    def _estimate_depth_from_intensity(self, intensity_image: np.ndarray) -> np.ndarray:
        import cv2
        from scipy.ndimage import sobel, gaussian_filter
        
        if len(intensity_image.shape) == 3:
            gray = cv2.cvtColor(intensity_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = intensity_image
        
        grad_x = sobel(gray.astype(np.float64), axis=1)
        grad_y = sobel(gray.astype(np.float64), axis=0)
        
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        depth_estimate = gray.astype(np.float64) + grad_magnitude * 0.3
        depth_estimate = gaussian_filter(depth_estimate, sigma=2)
        
        depth_estimate = (depth_estimate - depth_estimate.min()) / (depth_estimate.max() - depth_estimate.min() + 1e-8)
        depth_estimate = (depth_estimate * 255).astype(np.uint8)
        
        return depth_estimate
    
    def _correct_uneven_surface(self,
                                  depth_image: np.ndarray,
                                  surface_normals: np.ndarray) -> np.ndarray:
        from scipy.ndimage import gaussian_filter
        
        depth = depth_image.astype(np.float64)
        
        sigma = min(depth.shape) // 10
        if sigma < 5:
            sigma = 5
        
        smooth_surface = gaussian_filter(depth, sigma=sigma)
        
        residual = depth - smooth_surface
        
        normal_z = surface_normals[..., 2]
        weight = np.abs(normal_z - 1.0)
        
        adaptive_residual = residual * (1 - weight * 0.5)
        
        corrected = adaptive_residual - adaptive_residual.min()
        corrected = (corrected / corrected.max() * 255).astype(np.uint8)
        
        return corrected
    
    def _enhance_with_depth(self,
                              intensity_image: np.ndarray,
                              depth_image: np.ndarray) -> np.ndarray:
        import cv2
        
        if len(intensity_image.shape) == 3:
            intensity = cv2.cvtColor(intensity_image, cv2.COLOR_RGB2GRAY)
        else:
            intensity = intensity_image
        
        if len(depth_image.shape) == 3:
            depth = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            depth = depth_image
        
        intensity_norm = intensity.astype(np.float64) / 255.0
        depth_norm = depth.astype(np.float64) / 255.0
        
        enhanced = 0.6 * intensity_norm + 0.4 * depth_norm
        enhanced = (enhanced * 255).astype(np.uint8)
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(enhanced)
        
        return enhanced
    
    def _estimate_module_size_stereo(self,
                                        intensity_image: np.ndarray,
                                        depth_image: np.ndarray) -> int:
        if len(intensity_image.shape) == 3:
            gray = cv2.cvtColor(intensity_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = intensity_image
        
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
            for i in range(5, 51):
                if n % i == 0:
                    divisors.append(i)
            return divisors
        
        candidates = []
        if h > w:
            candidates.extend(get_divisors(w))
        else:
            candidates.extend(get_divisors(h))
        
        if len(candidates) == 0:
            return gradient_estimate
        
        best_match = min(candidates, key=lambda x: (abs(x - gradient_estimate), -x))
        
        return best_match
    
    def _find_peaks(self, signal: np.ndarray, min_distance: int = 5) -> np.ndarray:
        if len(signal) < 3:
            return np.array([])
        
        peaks = []
        for i in range(1, len(signal) - 1):
            if signal[i] > signal[i-1] and signal[i] > signal[i+1]:
                peaks.append(i)
        
        if not peaks:
            return np.array([])
        
        peaks = np.array(peaks)
        peak_values = signal[peaks]
        
        sorted_indices = np.argsort(peak_values)[::-1]
        selected = []
        
        for idx in sorted_indices:
            peak = peaks[idx]
            valid = True
            for selected_peak in selected:
                if abs(peak - selected_peak) < min_distance:
                    valid = False
                    break
            if valid:
                selected.append(peak)
        
        return np.array(sorted(selected))
    
    def _extract_grid_stereo(self,
                               image: np.ndarray,
                               module_size: int) -> np.ndarray:
        h, w = image.shape[:2] if len(image.shape) > 2 else image.shape
        
        quiet_pixels = self.quiet_zone * module_size
        if quiet_pixels > 0 and h > 2 * quiet_pixels and w > 2 * quiet_pixels:
            if len(image.shape) == 3:
                image = image[quiet_pixels:-quiet_pixels, quiet_pixels:-quiet_pixels, :]
            else:
                image = image[quiet_pixels:-quiet_pixels, quiet_pixels:-quiet_pixels]
            h, w = image.shape[:2] if len(image.shape) > 2 else image.shape
        
        grid_h = h // module_size
        grid_w = w // module_size
        
        if len(image.shape) == 3:
            grid = np.zeros((grid_h, grid_w, image.shape[2]), dtype=np.uint8)
            for i in range(grid_h):
                for j in range(grid_w):
                    y = i * module_size + module_size // 2
                    x = j * module_size + module_size // 2
                    if y < h and x < w:
                        grid[i, j] = image[y, x].astype(np.uint8)
        else:
            grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
            for i in range(grid_h):
                for j in range(grid_w):
                    y = i * module_size + module_size // 2
                    x = j * module_size + module_size // 2
                    if y < h and x < w:
                        grid[i, j] = int(image[y, x])
        
        return grid
    
    def _detect_3d_finder_patterns(self,
                                      intensity_grid: np.ndarray,
                                      depth_grid: np.ndarray) -> List[Tuple[int, int]]:
        patterns = []
        h, w = intensity_grid.shape
        
        expected_int_pattern = np.array([
            [255, 64, 255],
            [64, 128, 64],
            [255, 64, 255]
        ], dtype=np.uint8)
        
        expected_depth_pattern = np.array([
            [255, 64, 255],
            [64, 192, 64],
            [255, 64, 255]
        ], dtype=np.uint8)
        
        for i in range(h - 2):
            for j in range(w - 2):
                int_region = intensity_grid[i:i+3, j:j+3]
                depth_region = depth_grid[i:i+3, j:j+3]
                
                int_similarity = np.mean(np.abs(int_region.astype(np.int16) - expected_int_pattern.astype(np.int16)))
                depth_similarity = np.mean(np.abs(depth_region.astype(np.int16) - expected_depth_pattern.astype(np.int16)))
                
                combined_similarity = 0.6 * int_similarity + 0.4 * depth_similarity
                
                if combined_similarity < 60:
                    patterns.append((i + 1, j + 1))
        
        return patterns
    
    def _decode_3d_format_info(self,
                                 intensity_grid: np.ndarray,
                                 depth_grid: np.ndarray) -> Dict[str, Any]:
        format_info = {
            'depth_levels': self.depth_levels,
            'mode': 'stereoscopic'
        }
        
        h, w = intensity_grid.shape
        
        if h > 3 and w > 3:
            int_format = intensity_grid[3, 0:2]
            depth_format = depth_grid[3, 0:2]
            
            if len(int_format) >= 1:
                level_idx = int_format[0] // 32
                possible_levels = 2 ** (level_idx + 1)
                if possible_levels in [4, 8, 16, 32, 64]:
                    format_info['depth_levels'] = possible_levels
        
        return format_info
    
    def _extract_3d_data_modules(self,
                                   intensity_grid: np.ndarray,
                                   depth_grid: np.ndarray,
                                   depth_levels: int) -> List[Tuple[int, int]]:
        h, w = intensity_grid.shape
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
                    int_val = intensity_grid[i, j]
                    depth_val = depth_grid[i, j]
                    
                    fused_val = int(0.4 * int_val + 0.6 * depth_val)
                    data_modules.append((fused_val, depth_val))
        
        return data_modules
    
    def _3d_to_binary(self,
                        data_modules: List[Tuple[int, int]],
                        depth_levels: int) -> str:
        bits_per_module = int(np.log2(depth_levels))
        binary_str = ''
        
        for fused_val, depth_val in data_modules:
            level = int((depth_val / 255.0) * (depth_levels - 1) + 0.5)
            level = max(0, min(level, depth_levels - 1))
            binary_str += format(level, f'0{bits_per_module}b')
        
        return binary_str
    
    def _calculate_confidence(self,
                                data_modules: List[Tuple[int, int]],
                                depth_levels: int) -> float:
        if not data_modules:
            return 0.0
        
        depth_values = [d for _, d in data_modules]
        fused_values = [f for f, _ in data_modules]
        
        step = 255.0 / (depth_levels - 1)
        
        depth_confidences = []
        for d in depth_values:
            nearest_level = round(d / step)
            nearest_val = nearest_level * step
            error = abs(d - nearest_val)
            conf = max(0, 1 - error / (step / 2))
            depth_confidences.append(conf)
        
        avg_depth_conf = np.mean(depth_confidences)
        
        correlation = np.corrcoef(fused_values, depth_values)[0, 1] if len(fused_values) > 1 else 0.5
        correlation_conf = max(0, correlation)
        
        total_confidence = 0.7 * avg_depth_conf + 0.3 * correlation_conf
        
        return float(total_confidence)
    
    def refine_with_micro_nano_denoising(self,
                                             depth_image: np.ndarray,
                                             intensity_image: np.ndarray,
                                             noise_std: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        from scipy.ndimage import gaussian_filter, median_filter
        
        if noise_std is None:
            noise_std = self.micro_nano_noise_std
        
        sigma = max(1, noise_std / 2)
        
        denoised_depth = median_filter(depth_image, size=3)
        denoised_depth = gaussian_filter(denoised_depth.astype(np.float64), sigma=sigma)
        denoised_depth = np.clip(denoised_depth, 0, 255).astype(np.uint8)
        
        denoised_intensity = median_filter(intensity_image, size=3)
        denoised_intensity = gaussian_filter(denoised_intensity.astype(np.float64), sigma=sigma * 0.5)
        denoised_intensity = np.clip(denoised_intensity, 0, 255).astype(np.uint8)
        
        return denoised_intensity, denoised_depth
