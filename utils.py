import numpy as np
from typing import Tuple, List, Optional

def text_to_binary(text: str) -> str:
    byte_data = text.encode('utf-8')
    return ''.join(format(byte, '08b') for byte in byte_data)

def binary_to_text(binary: str) -> str:
    byte_list = []
    for i in range(0, len(binary), 8):
        byte_str = binary[i:i+8]
        if len(byte_str) == 8:
            byte_list.append(int(byte_str, 2))
    try:
        return bytes(byte_list).decode('utf-8')
    except UnicodeDecodeError:
        return bytes(byte_list).decode('utf-8', errors='ignore')

def calculate_checksum(data: np.ndarray) -> int:
    return int(np.sum(data) % 256)

def verify_checksum(data: np.ndarray, checksum: int) -> bool:
    return calculate_checksum(data) == checksum

def generate_error_correction(data: np.ndarray, level: int = 2) -> np.ndarray:
    ec_data = []
    for i in range(len(data) - level + 1):
        window = data[i:i+level]
        ec_data.append(np.sum(window) % 256)
    return np.array(ec_data, dtype=np.uint8)

def add_quiet_zone(image: np.ndarray, zone_size: int) -> np.ndarray:
    if len(image.shape) == 3:
        h, w, c = image.shape
        new_h = h + 2 * zone_size
        new_w = w + 2 * zone_size
        new_image = np.ones((new_h, new_w, c), dtype=image.dtype) * 255
        new_image[zone_size:zone_size+h, zone_size:zone_size+w] = image
    else:
        h, w = image.shape
        new_h = h + 2 * zone_size
        new_w = w + 2 * zone_size
        new_image = np.ones((new_h, new_w), dtype=image.dtype) * 255
        new_image[zone_size:zone_size+h, zone_size:zone_size+w] = image
    return new_image

def remove_quiet_zone(image: np.ndarray, zone_size: int) -> np.ndarray:
    if len(image.shape) == 3:
        return image[zone_size:-zone_size, zone_size:-zone_size]
    else:
        return image[zone_size:-zone_size, zone_size:-zone_size]

def create_module_grid(data: np.ndarray, module_size: int) -> np.ndarray:
    h, w = data.shape[:2] if len(data.shape) > 2 else data.shape
    new_h = h * module_size
    new_w = w * module_size
    
    if len(data.shape) == 3:
        grid = np.zeros((new_h, new_w, data.shape[2]), dtype=data.dtype)
        for i in range(h):
            for j in range(w):
                grid[i*module_size:(i+1)*module_size, 
                     j*module_size:(j+1)*module_size] = data[i, j]
    else:
        grid = np.zeros((new_h, new_w), dtype=data.dtype)
        for i in range(h):
            for j in range(w):
                grid[i*module_size:(i+1)*module_size, 
                     j*module_size:(j+1)*module_size] = data[i, j]
    return grid

def extract_from_module_grid(grid: np.ndarray, module_size: int) -> np.ndarray:
    h, w = grid.shape[:2]
    new_h = h // module_size
    new_w = w // module_size
    
    if len(grid.shape) == 3:
        data = np.zeros((new_h, new_w, grid.shape[2]), dtype=grid.dtype)
        for i in range(new_h):
            for j in range(new_w):
                data[i, j] = grid[i*module_size + module_size//2, 
                                   j*module_size + module_size//2]
    else:
        data = np.zeros((new_h, new_w), dtype=grid.dtype)
        for i in range(new_h):
            for j in range(new_w):
                data[i, j] = grid[i*module_size + module_size//2, 
                                   j*module_size + module_size//2]
    return data

def add_micro_nano_noise(image: np.ndarray, std_dev: float = 2.0) -> np.ndarray:
    noise = np.random.normal(0, std_dev, image.shape)
    noisy = image.astype(np.float64) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def quantize_gray(image: np.ndarray, levels: int = 16) -> np.ndarray:
    step = 256 // levels
    quantized = np.round(image.astype(np.float64) / step) * step
    return np.clip(quantized, 0, 255).astype(np.uint8)

def quantize_hsv(hsv: np.ndarray, 
                 hue_bins: int = 8, 
                 sat_bins: int = 4, 
                 val_bins: int = 4) -> np.ndarray:
    quantized = hsv.copy()
    
    quantized[..., 0] = (quantized[..., 0] / (180 / hue_bins)).astype(np.uint8) * (180 // hue_bins)
    quantized[..., 1] = (quantized[..., 1] / (256 / sat_bins)).astype(np.uint8) * (256 // sat_bins)
    quantized[..., 2] = (quantized[..., 2] / (256 / val_bins)).astype(np.uint8) * (256 // val_bins)
    
    return quantized
