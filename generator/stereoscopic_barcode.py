import numpy as np
from typing import Tuple, Optional, List, Dict
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils import (
    text_to_binary, create_module_grid, add_quiet_zone,
    add_micro_nano_noise, quantize_gray
)


class Stereoscopic3DBarcode:
    def __init__(self,
                 module_size: int = Config.MODULE_SIZE,
                 quiet_zone: int = Config.QUIET_ZONE,
                 depth_levels: int = 16,
                 micro_nano_noise_std: float = Config.MICRO_NANO_NOISE_STD):
        self.module_size = module_size
        self.quiet_zone = quiet_zone
        self.depth_levels = depth_levels
        self.micro_nano_noise_std = micro_nano_noise_std
        
    def encode_stereoscopic_3d(self,
                                data: str,
                                grid_size: Optional[Tuple[int, int]] = None,
                                add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        binary_data = text_to_binary(data)
        
        bits_per_module = int(np.log2(self.depth_levels))
        
        if grid_size is None:
            total_modules_needed = (len(binary_data) + bits_per_module - 1) // bits_per_module
            reserved_count = 31
            side_length = int(np.ceil(np.sqrt(total_modules_needed + reserved_count)))
            while side_length * side_length - reserved_count < total_modules_needed:
                side_length += 1
            grid_size = (side_length, side_length)
        
        rows, cols = grid_size
        
        intensity_grid = np.zeros((rows, cols), dtype=np.uint8)
        depth_grid = np.zeros((rows, cols), dtype=np.uint8)
        
        finder_pattern_int, finder_pattern_depth = self._create_3d_finder_pattern()
        intensity_grid[:3, :3] = finder_pattern_int
        depth_grid[:3, :3] = finder_pattern_depth
        
        intensity_grid[:3, -3:] = finder_pattern_int
        depth_grid[:3, -3:] = finder_pattern_depth
        
        intensity_grid[-3:, :3] = finder_pattern_int
        depth_grid[-3:, :3] = finder_pattern_depth
        
        alignment_int, alignment_depth = self._create_3d_alignment_pattern()
        mid_row, mid_col = rows // 2 - 1, cols // 2 - 1
        if mid_row > 3 and mid_col > 3:
            intensity_grid[mid_row:mid_row+3, mid_col:mid_col+3] = alignment_int
            depth_grid[mid_row:mid_row+3, mid_col:mid_col+3] = alignment_depth
        
        format_int, format_depth = self._encode_3d_format_info(self.depth_levels)
        intensity_grid[3, 0:2] = format_int[:2]
        depth_grid[3, 0:2] = format_depth[:2]
        intensity_grid[0:2, 3] = format_int[2:4]
        depth_grid[0:2, 3] = format_depth[2:4]
        
        data_modules = self._data_module_positions(rows, cols)
        
        module_idx = 0
        for i, j in data_modules:
            if module_idx * bits_per_module >= len(binary_data):
                depth_value = 0
            else:
                start = module_idx * bits_per_module
                end = min(start + bits_per_module, len(binary_data))
                bits = binary_data[start:end]
                if len(bits) < bits_per_module:
                    bits = bits + '0' * (bits_per_module - len(bits))
                depth_value = int(bits, 2)
            
            depth_intensity = int((depth_value / (self.depth_levels - 1)) * 255)
            depth_grid[i, j] = depth_intensity
            
            intensity_grid[i, j] = self._depth_to_intensity(depth_value, self.depth_levels)
            module_idx += 1
        
        intensity_grid = quantize_gray(intensity_grid, 16)
        depth_grid = quantize_gray(depth_grid, self.depth_levels)
        
        intensity_image = create_module_grid(intensity_grid, self.module_size)
        depth_image = create_module_grid(depth_grid, self.module_size)
        
        if add_noise:
            intensity_image = self._add_surface_noise(intensity_image, depth_grid)
            depth_image = self._add_depth_noise(depth_image)
        
        intensity_image = add_quiet_zone(intensity_image, self.quiet_zone * self.module_size)
        depth_image = add_quiet_zone(depth_image, self.quiet_zone * self.module_size)
        
        point_cloud = self._generate_point_cloud(intensity_image, depth_image)
        
        return intensity_image, depth_image, point_cloud
    
    def _create_3d_finder_pattern(self) -> Tuple[np.ndarray, np.ndarray]:
        intensity = np.zeros((3, 3), dtype=np.uint8)
        depth = np.zeros((3, 3), dtype=np.uint8)
        
        intensity[0, 0] = 255
        intensity[0, 2] = 255
        intensity[2, 0] = 255
        intensity[2, 2] = 255
        intensity[1, 1] = 128
        intensity[0, 1] = 64
        intensity[1, 0] = 64
        intensity[1, 2] = 64
        intensity[2, 1] = 64
        
        depth[0, 0] = 255
        depth[0, 2] = 255
        depth[2, 0] = 255
        depth[2, 2] = 255
        depth[1, 1] = 192
        depth[0, 1] = 64
        depth[1, 0] = 64
        depth[1, 2] = 64
        depth[2, 1] = 64
        
        return intensity, depth
    
    def _create_3d_alignment_pattern(self) -> Tuple[np.ndarray, np.ndarray]:
        intensity = np.ones((3, 3), dtype=np.uint8) * 64
        depth = np.ones((3, 3), dtype=np.uint8) * 128
        
        intensity[1, 1] = 192
        depth[1, 1] = 255
        
        return intensity, depth
    
    def _encode_3d_format_info(self, depth_levels: int) -> Tuple[np.ndarray, np.ndarray]:
        level_idx = int(np.log2(depth_levels)) - 1
        format_value = min(level_idx * 32, 255)
        
        intensity = np.array([format_value, 255, format_value, 255], dtype=np.uint8)
        depth = np.array([128, 255, 128, 255], dtype=np.uint8)
        
        return intensity, depth
    
    def _depth_to_intensity(self, depth_value: int, depth_levels: int) -> int:
        base_intensity = int((depth_value / (depth_levels - 1)) * 200)
        return min(base_intensity + 32, 255)
    
    def _add_surface_noise(self, intensity_image: np.ndarray, depth_grid: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, self.micro_nano_noise_std, intensity_image.shape)
        
        h, w = intensity_image.shape
        for i in range(h):
            for j in range(w):
                depth_val = intensity_image[i, j]
                if depth_val > 200:
                    noise[i, j] *= 1.5
                elif depth_val < 50:
                    noise[i, j] *= 0.8
        
        noisy = intensity_image.astype(np.float64) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def _add_depth_noise(self, depth_image: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, self.micro_nano_noise_std * 0.5, depth_image.shape)
        noisy = depth_image.astype(np.float64) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def _generate_point_cloud(self, 
                               intensity_image: np.ndarray, 
                               depth_image: np.ndarray) -> np.ndarray:
        h, w = intensity_image.shape
        
        points = []
        for y in range(h):
            for x in range(w):
                z = depth_image[y, x]
                intensity = intensity_image[y, x]
                points.append([x, y, z, intensity])
        
        return np.array(points, dtype=np.float64)
    
    def _data_module_positions(self, rows: int, cols: int) -> List[Tuple[int, int]]:
        positions = []
        reserved = set()
        
        for i in range(3):
            for j in range(3):
                reserved.add((i, j))
                reserved.add((i, cols - 1 - j))
                reserved.add((rows - 1 - i, j))
        
        reserved.add((3, 0))
        reserved.add((3, 1))
        reserved.add((0, 3))
        reserved.add((1, 3))
        
        mid_row, mid_col = rows // 2 - 1, cols // 2 - 1
        if mid_row > 3 and mid_col > 3:
            for i in range(3):
                for j in range(3):
                    reserved.add((mid_row + i, mid_col + j))
        
        for i in range(rows):
            for j in range(cols):
                if (i, j) not in reserved:
                    positions.append((i, j))
        
        return positions
    
    def simulate_uneven_surface(self, 
                                 intensity_image: np.ndarray,
                                 depth_image: np.ndarray,
                                 amplitude: float = 10.0,
                                 frequency: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        h, w = intensity_image.shape
        y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        
        surface_wave = amplitude * (
            np.sin(frequency * x_coords) * np.cos(frequency * y_coords) +
            np.sin(2 * frequency * x_coords) * np.sin(frequency * y_coords) / 2
        )
        
        modified_depth = depth_image.astype(np.float64) + surface_wave
        modified_depth = np.clip(modified_depth, 0, 255).astype(np.uint8)
        
        intensity_mod = 0.5 * (surface_wave - surface_wave.min())
        modified_intensity = intensity_image.astype(np.float64) + intensity_mod
        modified_intensity = np.clip(modified_intensity, 0, 255).astype(np.uint8)
        
        return modified_intensity, modified_depth
    
    def add_printing_noise(self, 
                            image: np.ndarray,
                            dot_size_variation: float = 0.1,
                            edge_bleeding: bool = True) -> np.ndarray:
        from scipy.ndimage import gaussian_filter
        
        noisy = image.copy().astype(np.float64)
        
        noise = np.random.normal(0, dot_size_variation * 20, image.shape)
        noisy += noise
        
        if edge_bleeding:
            blurred = gaussian_filter(noisy, sigma=0.5)
            edge_mask = np.abs(np.gradient(noisy)[0]) + np.abs(np.gradient(noisy)[1])
            edge_mask = (edge_mask > 30).astype(np.float64)
            noisy = noisy * (1 - edge_mask * 0.3) + blurred * edge_mask * 0.3
        
        return np.clip(noisy, 0, 255).astype(np.uint8)
