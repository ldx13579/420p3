import numpy as np
from typing import Tuple, Optional, Dict, Any
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config


class ImagePreprocessor:
    def __init__(self,
                 noise_kernel_size: int = Config.NOISE_KERNEL_SIZE,
                 gray_threshold: int = Config.GRAY_THRESHOLD):
        self.noise_kernel_size = noise_kernel_size
        self.gray_threshold = gray_threshold
        self.processing_history: Dict[str, np.ndarray] = {}
    
    def preprocess(self, 
                   image: np.ndarray,
                   is_color: bool = False,
                   denoise_method: str = 'gaussian') -> Dict[str, Any]:
        self.processing_history = {}
        self.processing_history['original'] = image.copy()
        
        if is_color and len(image.shape) == 3:
            result = self._preprocess_color(image, denoise_method)
        else:
            result = self._preprocess_gray(image, denoise_method)
        
        return result
    
    def _preprocess_gray(self, 
                         image: np.ndarray,
                         denoise_method: str) -> Dict[str, Any]:
        if len(image.shape) == 3:
            gray = self.rgb_to_gray(image)
        else:
            gray = image.copy()
        self.processing_history['grayscale'] = gray
        
        denoised = self.denoise(gray, method=denoise_method)
        self.processing_history['denoised'] = denoised
        
        binary = self.binarize(denoised)
        self.processing_history['binary'] = binary
        
        enhanced = self.enhance_contrast(denoised)
        self.processing_history['enhanced'] = enhanced
        
        edges = self.detect_edges(denoised)
        self.processing_history['edges'] = edges
        
        return {
            'grayscale': gray,
            'denoised': denoised,
            'binary': binary,
            'enhanced': enhanced,
            'edges': edges,
            'history': self.processing_history
        }
    
    def _preprocess_color(self,
                          image: np.ndarray,
                          denoise_method: str) -> Dict[str, Any]:
        hsv = self.rgb_to_hsv(image)
        self.processing_history['hsv'] = hsv
        
        h, s, v = self.separate_hsv_channels(hsv)
        self.processing_history['h_channel'] = h
        self.processing_history['s_channel'] = s
        self.processing_history['v_channel'] = v
        
        h_denoised = self.denoise(h, method=denoise_method)
        s_denoised = self.denoise(s, method=denoise_method)
        v_denoised = self.denoise(v, method=denoise_method)
        
        self.processing_history['h_denoised'] = h_denoised
        self.processing_history['s_denoised'] = s_denoised
        self.processing_history['v_denoised'] = v_denoised
        
        hsv_denoised = np.stack([h_denoised, s_denoised, v_denoised], axis=-1)
        rgb_denoised = self.hsv_to_rgb(hsv_denoised)
        self.processing_history['rgb_denoised'] = rgb_denoised
        
        gray_from_rgb = self.rgb_to_gray(image)
        self.processing_history['grayscale_from_rgb'] = gray_from_rgb
        
        return {
            'hsv': hsv,
            'h_channel': h,
            's_channel': s,
            'v_channel': v,
            'h_denoised': h_denoised,
            's_denoised': s_denoised,
            'v_denoised': v_denoised,
            'rgb_denoised': rgb_denoised,
            'grayscale': gray_from_rgb,
            'history': self.processing_history
        }
    
    def rgb_to_gray(self, rgb_image: np.ndarray) -> np.ndarray:
        if len(rgb_image.shape) != 3:
            return rgb_image
        gray = 0.299 * rgb_image[..., 0] + 0.587 * rgb_image[..., 1] + 0.114 * rgb_image[..., 2]
        return gray.astype(np.uint8)
    
    def rgb_to_hsv(self, rgb_image: np.ndarray) -> np.ndarray:
        import cv2
        return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    
    def hsv_to_rgb(self, hsv_image: np.ndarray) -> np.ndarray:
        import cv2
        return cv2.cvtColor(hsv_image.astype(np.uint8), cv2.COLOR_HSV2RGB)
    
    def separate_hsv_channels(self, hsv_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = hsv_image[..., 0]
        s = hsv_image[..., 1]
        v = hsv_image[..., 2]
        return h, s, v
    
    def denoise(self, 
                image: np.ndarray,
                method: str = 'gaussian',
                kernel_size: Optional[int] = None) -> np.ndarray:
        if kernel_size is None:
            kernel_size = self.noise_kernel_size
        
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        import cv2
        
        if method == 'gaussian':
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        elif method == 'median':
            return cv2.medianBlur(image, kernel_size)
        elif method == 'bilateral':
            return cv2.bilateralFilter(image, kernel_size, 75, 75)
        elif method == 'nl_means':
            if len(image.shape) == 3:
                return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
        else:
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def binarize(self,
                 image: np.ndarray,
                 threshold: Optional[int] = None,
                 method: str = 'otsu') -> np.ndarray:
        import cv2
        
        if threshold is None:
            threshold = self.gray_threshold
        
        if len(image.shape) == 3:
            gray = self.rgb_to_gray(image)
        else:
            gray = image
        
        if method == 'otsu':
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == 'adaptive':
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)
        else:
            _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        
        return binary
    
    def enhance_contrast(self,
                         image: np.ndarray,
                         method: str = 'clahe') -> np.ndarray:
        import cv2
        
        if method == 'clahe':
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if len(image.shape) == 3:
                lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
                lab[..., 0] = clahe.apply(lab[..., 0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            else:
                return clahe.apply(image)
        elif method == 'hist_eq':
            if len(image.shape) == 3:
                lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
                lab[..., 0] = cv2.equalizeHist(lab[..., 0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            else:
                return cv2.equalizeHist(image)
        else:
            return image
    
    def detect_edges(self,
                     image: np.ndarray,
                     threshold1: int = Config.EDGE_DETECTION_THRESHOLD1,
                     threshold2: int = Config.EDGE_DETECTION_THRESHOLD2) -> np.ndarray:
        import cv2
        
        if len(image.shape) == 3:
            gray = self.rgb_to_gray(image)
        else:
            gray = image
        
        edges = cv2.Canny(gray, threshold1, threshold2)
        return edges
    
    def correct_perspective(self,
                             image: np.ndarray,
                             corners: np.ndarray) -> np.ndarray:
        import cv2
        
        if len(corners) != 4:
            return image
        
        corners = corners.reshape(4, 2).astype(np.float32)
        
        sum_corners = corners.sum(axis=1)
        tl = corners[np.argmin(sum_corners)]
        br = corners[np.argmax(sum_corners)]
        
        diff_corners = np.diff(corners, axis=1)
        tr = corners[np.argmin(diff_corners)]
        bl = corners[np.argmax(diff_corners)]
        
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        
        dst = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32)
        
        src = np.array([tl, tr, br, bl], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(src, dst)
        
        if len(image.shape) == 3:
            warped = cv2.warpPerspective(image, M, (width, height))
        else:
            warped = cv2.warpPerspective(image, M, (width, height))
        
        return warped
    
    def normalize_illumination(self, image: np.ndarray) -> np.ndarray:
        import cv2
        
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            l = l.astype(np.float32)
            local_mean = cv2.GaussianBlur(l, (25, 25), 0)
            local_std = cv2.GaussianBlur((l - local_mean) ** 2, (25, 25), 0)
            local_std = np.sqrt(local_std + 1e-8)
            
            normalized = (l - local_mean) / (local_std + 1e-8)
            normalized = normalized * 127 + 128
            normalized = np.clip(normalized, 0, 255).astype(np.uint8)
            
            lab_normalized = cv2.merge([normalized, a, b])
            return cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2RGB)
        else:
            img = image.astype(np.float32)
            local_mean = cv2.GaussianBlur(img, (25, 25), 0)
            local_std = cv2.GaussianBlur((img - local_mean) ** 2, (25, 25), 0)
            local_std = np.sqrt(local_std + 1e-8)
            
            normalized = (img - local_mean) / (local_std + 1e-8)
            normalized = normalized * 127 + 128
            return np.clip(normalized, 0, 255).astype(np.uint8)
