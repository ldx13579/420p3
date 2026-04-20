import numpy as np
from typing import Tuple, Optional, Dict, Any
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config


class DepthProcessor:
    def __init__(self,
                 depth_min: int = Config.DEPTH_MIN,
                 depth_max: int = Config.DEPTH_MAX,
                 micro_nano_noise_std: float = Config.MICRO_NANO_NOISE_STD):
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.micro_nano_noise_std = micro_nano_noise_std
        self.processing_history: Dict[str, np.ndarray] = {}
    
    def process_depth(self,
                      depth_image: np.ndarray,
                      intensity_image: Optional[np.ndarray] = None) -> Dict[str, Any]:
        self.processing_history = {}
        self.processing_history['original_depth'] = depth_image.copy()
        if intensity_image is not None:
            self.processing_history['intensity'] = intensity_image.copy()
        
        normalized = self.normalize_depth(depth_image)
        self.processing_history['normalized'] = normalized
        
        denoised = self.denoise_depth(normalized)
        self.processing_history['denoised_depth'] = denoised
        
        edges = self.detect_depth_edges(denoised)
        self.processing_history['depth_edges'] = edges
        
        segmented = self.segment_depth(denoised)
        self.processing_history['depth_segmented'] = segmented
        
        if intensity_image is not None:
            fused = self.fuse_depth_intensity(denoised, intensity_image)
            self.processing_history['fused'] = fused
        else:
            fused = None
        
        return {
            'normalized': normalized,
            'denoised': denoised,
            'edges': edges,
            'segmented': segmented,
            'fused': fused,
            'history': self.processing_history
        }
    
    def normalize_depth(self, depth_image: np.ndarray) -> np.ndarray:
        d_min = depth_image.min()
        d_max = depth_image.max()
        
        if d_max - d_min < 1:
            return depth_image
        
        normalized = (depth_image - d_min) / (d_max - d_min)
        normalized = normalized * (self.depth_max - self.depth_min) + self.depth_min
        
        return normalized.astype(np.uint8)
    
    def denoise_depth(self,
                       depth_image: np.ndarray,
                       method: str = 'guided') -> np.ndarray:
        import cv2
        
        if method == 'guided':
            if len(depth_image.shape) == 3:
                gray_guide = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
            else:
                gray_guide = depth_image
            
            radius = 5
            eps = 0.1 * 255 * 0.1 * 255
            return self._guided_filter(gray_guide, depth_image, radius, eps)
        
        elif method == 'median':
            return cv2.medianBlur(depth_image, 5)
        
        elif method == 'bilateral':
            if len(depth_image.shape) == 3:
                return cv2.bilateralFilter(depth_image, 9, 75, 75)
            else:
                return cv2.bilateralFilter(depth_image, 9, 75, 75)
        
        else:
            return cv2.GaussianBlur(depth_image, (5, 5), 0)
    
    def _guided_filter(self, 
                       guide: np.ndarray, 
                       src: np.ndarray, 
                       radius: int, 
                       eps: float) -> np.ndarray:
        import cv2
        
        guide = guide.astype(np.float64)
        src = src.astype(np.float64)
        
        mean_guide = cv2.boxFilter(guide, -1, (radius, radius))
        mean_src = cv2.boxFilter(src, -1, (radius, radius))
        mean_guide_src = cv2.boxFilter(guide * src, -1, (radius, radius))
        
        cov_guide_src = mean_guide_src - mean_guide * mean_src
        var_guide = cv2.boxFilter(guide * guide, -1, (radius, radius)) - mean_guide * mean_guide
        
        a = cov_guide_src / (var_guide + eps)
        b = mean_src - a * mean_guide
        
        mean_a = cv2.boxFilter(a, -1, (radius, radius))
        mean_b = cv2.boxFilter(b, -1, (radius, radius))
        
        dst = mean_a * guide + mean_b
        
        return dst.astype(np.uint8)
    
    def detect_depth_edges(self,
                            depth_image: np.ndarray,
                            method: str = 'sobel') -> np.ndarray:
        import cv2
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        if method == 'sobel':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            magnitude = np.sqrt(sobelx**2 + sobely**2)
            magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
            
            return magnitude
        
        elif method == 'laplacian':
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            laplacian = np.abs(laplacian)
            laplacian = (laplacian / laplacian.max() * 255).astype(np.uint8)
            return laplacian
        
        else:
            return cv2.Canny(gray, 50, 150)
    
    def segment_depth(self,
                      depth_image: np.ndarray,
                      num_levels: int = 16) -> np.ndarray:
        import cv2
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        flat = gray.flatten()
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(
            flat.astype(np.float32),
            num_levels,
            None,
            criteria,
            10,
            cv2.KMEANS_PP_CENTERS
        )
        
        centers = np.sort(centers.flatten())
        labels = labels.reshape(gray.shape)
        
        segmented = np.zeros_like(gray)
        for i, center in enumerate(centers):
            segmented[labels == i] = int(center)
        
        return segmented
    
    def fuse_depth_intensity(self,
                              depth_image: np.ndarray,
                              intensity_image: np.ndarray) -> np.ndarray:
        import cv2
        
        if len(depth_image.shape) == 3:
            depth_gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            depth_gray = depth_image
        
        if len(intensity_image.shape) == 3:
            intensity_gray = cv2.cvtColor(intensity_image, cv2.COLOR_RGB2GRAY)
        else:
            intensity_gray = intensity_image
        
        depth_norm = depth_gray.astype(np.float64) / 255.0
        intensity_norm = intensity_gray.astype(np.float64) / 255.0
        
        fused = 0.6 * depth_norm + 0.4 * intensity_norm
        fused = (fused * 255).astype(np.uint8)
        
        return fused
    
    def estimate_surface_normals(self, depth_image: np.ndarray) -> np.ndarray:
        import cv2
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        depth = gray.astype(np.float64)
        
        sobelx = cv2.Sobel(depth, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(depth, cv2.CV_64F, 0, 1, ksize=3)
        
        normals = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.float64)
        normals[..., 0] = -sobelx
        normals[..., 1] = -sobely
        normals[..., 2] = 1.0
        
        magnitude = np.sqrt(np.sum(normals**2, axis=-1, keepdims=True))
        magnitude[magnitude == 0] = 1.0
        normals = normals / magnitude
        
        return normals
    
    def fill_depth_holes(self, 
                         depth_image: np.ndarray,
                         method: str = 'inpaint') -> np.ndarray:
        import cv2
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        mask = (gray == 0).astype(np.uint8)
        
        if method == 'inpaint':
            return cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA)
        
        elif method == 'dilate':
            kernel = np.ones((5, 5), np.uint8)
            return cv2.dilate(gray, kernel, iterations=1)
        
        else:
            return gray
    
    def extract_depth_features(self,
                                depth_image: np.ndarray,
                                module_size: int = Config.MODULE_SIZE) -> Dict[str, np.ndarray]:
        import cv2
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        h, w = gray.shape
        grid_h = h // module_size
        grid_w = w // module_size
        
        depth_values = np.zeros((grid_h, grid_w), dtype=np.float64)
        depth_var = np.zeros((grid_h, grid_w), dtype=np.float64)
        
        for i in range(grid_h):
            for j in range(grid_w):
                y_start = i * module_size
                y_end = y_start + module_size
                x_start = j * module_size
                x_end = x_start + module_size
                
                module_region = gray[y_start:y_end, x_start:x_end]
                depth_values[i, j] = np.mean(module_region)
                depth_var[i, j] = np.var(module_region)
        
        return {
            'mean_depth': depth_values.astype(np.uint8),
            'depth_variance': depth_var,
            'grid_size': (grid_h, grid_w)
        }
    
    def correct_surface_curvature(self,
                                   depth_image: np.ndarray,
                                   intensity_image: Optional[np.ndarray] = None) -> np.ndarray:
        import cv2
        from scipy.ndimage import gaussian_filter
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        depth = gray.astype(np.float64)
        
        sigma = 30
        smooth_surface = gaussian_filter(depth, sigma=sigma)
        
        corrected = depth - smooth_surface
        
        corrected = corrected - corrected.min()
        corrected = (corrected / corrected.max() * 255).astype(np.uint8)
        
        return corrected
