import numpy as np
from typing import Tuple, Optional, List
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils import (
    text_to_binary, create_module_grid, add_quiet_zone,
    quantize_gray, quantize_hsv, rgb_to_hsv
)

try:
    from error_correction import ErrorCorrection, binary_to_bytes, bytes_to_binary
    EC_AVAILABLE = True
except ImportError:
    EC_AVAILABLE = False


class Planar3DBarcode:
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
                 error_correction: bool = True,
                 ec_level: str = 'M'):
        self.module_size = module_size
        self.quiet_zone = quiet_zone
        self.gray_levels = gray_levels
        self.error_correction_enabled = error_correction and EC_AVAILABLE
        self.ec_level = ec_level
        
        if self.error_correction_enabled:
            self.error_corrector = ErrorCorrection(ec_level=ec_level)
        
    def _calculate_min_grid_size(self, data_modules_needed: int) -> int:
        n = 7
        while True:
            reserved = 27
            reserved += 4
            mid = n // 2 - 1
            if mid > 3:
                reserved += 9
            available = n * n - reserved
            if available >= data_modules_needed:
                return n
            n += 1
    
    def encode_gray_3d(self, 
                        data: str,
                        grid_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        binary_data = text_to_binary(data)
        
        if self.error_correction_enabled:
            data_bytes = binary_to_bytes(binary_data)
            data_length = len(data_bytes)
            
            length_bytes = data_length.to_bytes(2, byteorder='big')
            data_with_length = length_bytes + data_bytes
            
            encoded_bytes = self.error_corrector.encode(data_with_length)
            binary_data = bytes_to_binary(encoded_bytes)
        
        bits_per_module = int(np.log2(self.gray_levels))
        
        if grid_size is None:
            total_modules_needed = (len(binary_data) + bits_per_module - 1) // bits_per_module
            side_length = self._calculate_min_grid_size(total_modules_needed)
            grid_size = (side_length, side_length)
        
        rows, cols = grid_size
        barcode_grid = np.zeros((rows, cols), dtype=np.uint8)
        
        finder_pattern = self._create_finder_pattern()
        barcode_grid[:3, :3] = finder_pattern
        barcode_grid[:3, -3:] = finder_pattern
        barcode_grid[-3:, :3] = finder_pattern
        
        alignment_pattern = self._create_alignment_pattern()
        mid_row, mid_col = rows // 2 - 1, cols // 2 - 1
        if mid_row > 3 and mid_col > 3:
            barcode_grid[mid_row:mid_row+3, mid_col:mid_col+3] = alignment_pattern
        
        ec_level_idx = list(self.EC_LEVELS.keys()).index(self.ec_level) if self.ec_level in self.EC_LEVELS else 1
        format_info = self._encode_format_info('gray', self.gray_levels, ec_level_idx, self.error_correction_enabled)
        barcode_grid[3, 0:2] = format_info[:2]
        barcode_grid[0:2, 3] = format_info[2:4]
        
        data_modules = self._data_module_positions(rows, cols)
        
        module_idx = 0
        for i, j in data_modules:
            if module_idx * bits_per_module >= len(binary_data):
                gray_value = 0
            else:
                start = module_idx * bits_per_module
                end = min(start + bits_per_module, len(binary_data))
                bits = binary_data[start:end]
                if len(bits) < bits_per_module:
                    bits = bits + '0' * (bits_per_module - len(bits))
                gray_value = int(bits, 2)
            
            gray_intensity = int((gray_value / (self.gray_levels - 1)) * 255)
            barcode_grid[i, j] = gray_intensity
            module_idx += 1
        
        barcode_image = create_module_grid(barcode_grid, self.module_size)
        barcode_image = add_quiet_zone(barcode_image, self.quiet_zone * self.module_size)
        
        return barcode_image
    
    def encode_color_3d(self,
                         data: str,
                         grid_size: Optional[Tuple[int, int]] = None,
                         hue_bins: int = Config.HSV_HUE_BINS,
                         sat_bins: int = Config.HSV_SAT_BINS,
                         val_bins: int = Config.HSV_VAL_BINS) -> np.ndarray:
        binary_data = text_to_binary(data)
        
        if self.error_correction_enabled:
            data_bytes = binary_to_bytes(binary_data)
            data_length = len(data_bytes)
            
            length_bytes = data_length.to_bytes(2, byteorder='big')
            data_with_length = length_bytes + data_bytes
            
            encoded_bytes = self.error_corrector.encode(data_with_length)
            binary_data = bytes_to_binary(encoded_bytes)
        
        bits_per_module = int(np.log2(hue_bins)) + int(np.log2(sat_bins)) + int(np.log2(val_bins))
        
        if grid_size is None:
            total_modules_needed = (len(binary_data) + bits_per_module - 1) // bits_per_module
            side_length = self._calculate_min_grid_size(total_modules_needed)
            grid_size = (side_length, side_length)
        
        rows, cols = grid_size
        barcode_grid = np.zeros((rows, cols, 3), dtype=np.uint8)
        
        finder_pattern = self._create_color_finder_pattern()
        barcode_grid[:3, :3] = finder_pattern
        barcode_grid[:3, -3:] = finder_pattern
        barcode_grid[-3:, :3] = finder_pattern
        
        alignment_pattern = self._create_color_alignment_pattern()
        mid_row, mid_col = rows // 2 - 1, cols // 2 - 1
        if mid_row > 3 and mid_col > 3:
            barcode_grid[mid_row:mid_row+3, mid_col:mid_col+3] = alignment_pattern
        
        ec_level_idx = list(self.EC_LEVELS.keys()).index(self.ec_level) if self.ec_level in self.EC_LEVELS else 1
        format_info = self._encode_color_format_info(hue_bins, sat_bins, val_bins, ec_level_idx, self.error_correction_enabled)
        barcode_grid[3, 0] = [format_info[0], 255, 255]
        barcode_grid[3, 1] = [format_info[1], 255, 255]
        barcode_grid[0, 3] = [format_info[2], 255, 255]
        barcode_grid[1, 3] = [format_info[3], 255, 255]
        
        data_modules = self._data_module_positions(rows, cols)
        
        hue_bits = int(np.log2(hue_bins))
        sat_bits = int(np.log2(sat_bins))
        val_bits = int(np.log2(val_bins))
        
        module_idx = 0
        for i, j in data_modules:
            start = module_idx * bits_per_module
            
            if start >= len(binary_data):
                h_val, s_val, v_val = 0, 0, 0
            else:
                end = min(start + hue_bits, len(binary_data))
                h_bits_val = binary_data[start:end]
                if len(h_bits_val) < hue_bits:
                    h_bits_val = h_bits_val + '0' * (hue_bits - len(h_bits_val))
                h_val = int(h_bits_val, 2)
                
                start_s = end
                end_s = min(start_s + sat_bits, len(binary_data))
                s_bits_val = binary_data[start_s:end_s]
                if len(s_bits_val) < sat_bits:
                    s_bits_val = s_bits_val + '0' * (sat_bits - len(s_bits_val))
                s_val = int(s_bits_val, 2)
                
                start_v = end_s
                end_v = min(start_v + val_bits, len(binary_data))
                v_bits_val = binary_data[start_v:end_v]
                if len(v_bits_val) < val_bits:
                    v_bits_val = v_bits_val + '0' * (val_bits - len(v_bits_val))
                v_val = int(v_bits_val, 2)
            
            if hue_bins > 1:
                h = int((h_val / (hue_bins - 1)) * 179)
            else:
                h = 0
            
            if sat_bins > 1:
                s = int((s_val / (sat_bins - 1)) * 191) + 64
            else:
                s = 255
            
            if val_bins > 1:
                v = int((v_val / (val_bins - 1)) * 191) + 64
            else:
                v = 255
            
            barcode_grid[i, j] = [h, s, v]
            module_idx += 1
        
        import cv2
        barcode_grid_rgb = cv2.cvtColor(barcode_grid.astype(np.uint8), cv2.COLOR_HSV2RGB)
        barcode_image = create_module_grid(barcode_grid_rgb, self.module_size)
        barcode_image = add_quiet_zone(barcode_image, self.quiet_zone * self.module_size)
        
        return barcode_image
    
    def _create_finder_pattern(self) -> np.ndarray:
        pattern = np.zeros((3, 3), dtype=np.uint8)
        pattern[1, 1] = 255
        pattern[0, :] = 0
        pattern[:, 0] = 0
        pattern[2, :] = 0
        pattern[:, 2] = 0
        pattern[1, 1] = 255
        pattern[0, 0] = 255
        pattern[0, 2] = 255
        pattern[2, 0] = 255
        pattern[2, 2] = 255
        pattern[0, 1] = 0
        pattern[1, 0] = 0
        pattern[1, 2] = 0
        pattern[2, 1] = 0
        pattern[1, 1] = 128
        return pattern
    
    def _create_color_finder_pattern(self) -> np.ndarray:
        pattern = np.zeros((3, 3, 3), dtype=np.uint8)
        pattern[0, 0] = [0, 255, 255]
        pattern[0, 2] = [0, 255, 255]
        pattern[2, 0] = [0, 255, 255]
        pattern[2, 2] = [0, 255, 255]
        pattern[1, 1] = [60, 255, 255]
        pattern[0, 1] = [120, 255, 128]
        pattern[1, 0] = [120, 255, 128]
        pattern[1, 2] = [120, 255, 128]
        pattern[2, 1] = [120, 255, 128]
        return pattern
    
    def _create_alignment_pattern(self) -> np.ndarray:
        pattern = np.ones((3, 3), dtype=np.uint8) * 64
        pattern[1, 1] = 192
        return pattern
    
    def _create_color_alignment_pattern(self) -> np.ndarray:
        pattern = np.ones((3, 3, 3), dtype=np.uint8) * [30, 128, 128]
        pattern[1, 1] = [30, 255, 255]
        return pattern
    
    def _encode_format_info(self, mode: str, gray_levels: int, ec_level_idx: int = 1, ec_enabled: bool = True) -> np.ndarray:
        level_idx = int(np.log2(gray_levels)) - 1
        
        format_value = (level_idx << 4) | (ec_level_idx << 1) | (1 if ec_enabled else 0)
        
        checksum = (level_idx + ec_level_idx + (1 if ec_enabled else 0)) % 16
        
        format_bits = np.array([format_value, checksum * 10, format_value, checksum * 10], dtype=np.uint8)
        return format_bits
    
    def _encode_color_format_info(self, hue_bins: int, sat_bins: int, val_bins: int, 
                                    ec_level_idx: int = 1, ec_enabled: bool = True) -> np.ndarray:
        h_idx = int(np.log2(hue_bins)) - 1
        s_idx = int(np.log2(sat_bins)) - 1
        v_idx = int(np.log2(val_bins)) - 1
        
        format_value = (h_idx << 5) | (s_idx << 3) | (v_idx << 1) | (1 if ec_enabled else 0)
        
        checksum = (h_idx + s_idx + v_idx + ec_level_idx + (1 if ec_enabled else 0)) % 16
        
        return np.array([format_value, checksum * 10, format_value, checksum * 10], dtype=np.uint8)
    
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
