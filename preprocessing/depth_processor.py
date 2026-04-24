import sys
import os

try:
    import numpy as np
except ImportError:
    raise ImportError(
        "缺少依赖库 'numpy'。请运行: pip install numpy"
    )

try:
    import cv2
except ImportError:
    raise ImportError(
        "缺少依赖库 'opencv-python'。请运行: pip install opencv-python"
    )

try:
    from scipy.ndimage import gaussian_filter
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

from typing import Tuple, Optional, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config


def validate_image(image: Any, param_name: str = "image") -> None:
    if image is None:
        raise ValueError(f"{param_name} 不能为 None")
    
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{param_name} 必须是 numpy.ndarray 类型，当前类型: {type(image)}")
    
    if image.size == 0:
        raise ValueError(f"{param_name} 不能为空数组")
    
    if image.ndim not in (2, 3):
        raise ValueError(f"{param_name} 必须是 2D 或 3D 数组，当前维度: {image.ndim}")
    
    if image.dtype not in (np.uint8, np.float32, np.float64, np.int32, np.int64):
        raise TypeError(f"{param_name} 不支持的数据类型: {image.dtype}")


def validate_optional_image(image: Any, param_name: str = "image") -> None:
    if image is not None:
        validate_image(image, param_name)


class DepthProcessor:
    def __init__(self,
                 depth_min: int = Config.DEPTH_MIN,
                 depth_max: int = Config.DEPTH_MAX,
                 micro_nano_noise_std: float = Config.MICRO_NANO_NOISE_STD):
        if depth_min < 0:
            raise ValueError(f"depth_min 不能为负数: {depth_min}")
        if depth_max > 255:
            raise ValueError(f"depth_max 不能超过 255: {depth_max}")
        if depth_min >= depth_max:
            raise ValueError(f"depth_min ({depth_min}) 必须小于 depth_max ({depth_max})")
        
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.micro_nano_noise_std = micro_nano_noise_std
        self.processing_history: Dict[str, np.ndarray] = {}
    
    def process_depth(self,
                      depth_image: np.ndarray,
                      intensity_image: Optional[np.ndarray] = None) -> Dict[str, Any]:
        validate_image(depth_image, "depth_image")
        validate_optional_image(intensity_image, "intensity_image")
        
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
    
    def normalize_depth(self, 
                        depth_image: np.ndarray,
                        robust: bool = True,
                        lower_percentile: float = 2.0,
                        upper_percentile: float = 98.0) -> np.ndarray:
        validate_image(depth_image, "depth_image")
        
        if robust:
            d_min = np.percentile(depth_image, lower_percentile)
            d_max = np.percentile(depth_image, upper_percentile)
        else:
            d_min = depth_image.min()
            d_max = depth_image.max()
        
        if d_max - d_min < 1:
            return depth_image.astype(np.uint8)
        
        normalized = (depth_image.astype(np.float64) - d_min) / (d_max - d_min)
        normalized = normalized * (self.depth_max - self.depth_min) + self.depth_min
        normalized = np.clip(normalized, self.depth_min, self.depth_max)
        
        return normalized.astype(np.uint8)
    
    def denoise_depth(self,
                       depth_image: np.ndarray,
                       method: str = 'guided') -> np.ndarray:
        validate_image(depth_image, "depth_image")
        
        valid_methods = ['guided', 'median', 'bilateral', 'gaussian']
        if method not in valid_methods:
            raise ValueError(f"无效的去噪方法: {method}。有效方法: {valid_methods}")
        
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
            return cv2.bilateralFilter(depth_image, 9, 75, 75)
        
        else:
            return cv2.GaussianBlur(depth_image, (5, 5), 0)
    
    def _guided_filter(self, 
                       guide: np.ndarray, 
                       src: np.ndarray, 
                       radius: int, 
                       eps: float) -> np.ndarray:
        validate_image(guide, "guide")
        validate_image(src, "src")
        
        if radius <= 0:
            raise ValueError(f"radius 必须为正数: {radius}")
        if eps < 0:
            raise ValueError(f"eps 不能为负数: {eps}")
        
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
        
        return np.clip(dst, 0, 255).astype(np.uint8)
    
    def detect_depth_edges(self,
                            depth_image: np.ndarray,
                            method: str = 'sobel') -> np.ndarray:
        validate_image(depth_image, "depth_image")
        
        valid_methods = ['sobel', 'laplacian', 'canny']
        if method not in valid_methods:
            raise ValueError(f"无效的边缘检测方法: {method}。有效方法: {valid_methods}")
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        if method == 'sobel':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            magnitude = np.sqrt(sobelx**2 + sobely**2)
            max_mag = magnitude.max()
            if max_mag > 0:
                magnitude = (magnitude / max_mag * 255).astype(np.uint8)
            else:
                magnitude = np.zeros_like(gray, dtype=np.uint8)
            
            return magnitude
        
        elif method == 'laplacian':
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            laplacian = np.abs(laplacian)
            max_lap = laplacian.max()
            if max_lap > 0:
                laplacian = (laplacian / max_lap * 255).astype(np.uint8)
            else:
                laplacian = np.zeros_like(gray, dtype=np.uint8)
            return laplacian
        
        else:
            return cv2.Canny(gray, 50, 150)
    
    def segment_depth(self,
                      depth_image: np.ndarray,
                      num_levels: int = 16) -> np.ndarray:
        validate_image(depth_image, "depth_image")
        
        if num_levels < 2:
            raise ValueError(f"num_levels 必须至少为 2: {num_levels}")
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        flat = gray.flatten()
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        
        try:
            _, labels, centers = cv2.kmeans(
                flat.astype(np.float32),
                num_levels,
                None,
                criteria,
                10,
                cv2.KMEANS_PP_CENTERS
            )
        except cv2.error as e:
            raise RuntimeError(f"K-means 分割失败: {e}")
        
        centers = np.sort(centers.flatten())
        labels = labels.reshape(gray.shape)
        
        segmented = np.zeros_like(gray)
        for i, center in enumerate(centers):
            segmented[labels == i] = int(center)
        
        return segmented
    
    def fuse_depth_intensity(self,
                              depth_image: np.ndarray,
                              intensity_image: np.ndarray) -> np.ndarray:
        validate_image(depth_image, "depth_image")
        validate_image(intensity_image, "intensity_image")
        
        if depth_image.shape[:2] != intensity_image.shape[:2]:
            raise ValueError(
                f"depth_image 和 intensity_image 尺寸不匹配: "
                f"{depth_image.shape[:2]} vs {intensity_image.shape[:2]}"
            )
        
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
        fused = np.clip(fused * 255, 0, 255).astype(np.uint8)
        
        return fused
    
    def estimate_surface_normals(self, depth_image: np.ndarray) -> np.ndarray:
        validate_image(depth_image, "depth_image")
        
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
        validate_image(depth_image, "depth_image")
        
        valid_methods = ['inpaint', 'dilate']
        if method not in valid_methods:
            raise ValueError(f"无效的孔洞填充方法: {method}。有效方法: {valid_methods}")
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        mask = (gray == 0).astype(np.uint8)
        
        if np.sum(mask) == 0:
            return gray
        
        if method == 'inpaint':
            return cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA)
        
        elif method == 'dilate':
            kernel = np.ones((5, 5), np.uint8)
            return cv2.dilate(gray, kernel, iterations=1)
        
        return gray
    
    def extract_depth_features(self,
                                depth_image: np.ndarray,
                                module_size: int = Config.MODULE_SIZE) -> Dict[str, np.ndarray]:
        validate_image(depth_image, "depth_image")
        
        if module_size <= 0:
            raise ValueError(f"module_size 必须为正数: {module_size}")
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        h, w = gray.shape
        grid_h = h // module_size
        grid_w = w // module_size
        
        if grid_h == 0 or grid_w == 0:
            raise ValueError(
                f"图像尺寸 ({h}, {w}) 小于 module_size ({module_size})"
            )
        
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
            'mean_depth': np.clip(depth_values, 0, 255).astype(np.uint8),
            'depth_variance': depth_var,
            'grid_size': (grid_h, grid_w)
        }
    
    def correct_surface_curvature(self,
                                   depth_image: np.ndarray,
                                   intensity_image: Optional[np.ndarray] = None) -> np.ndarray:
        if not _HAS_SCIPY:
            raise ImportError(
                "缺少依赖库 'scipy'。请运行: pip install scipy"
            )
        
        validate_image(depth_image, "depth_image")
        validate_optional_image(intensity_image, "intensity_image")
        
        if len(depth_image.shape) == 3:
            gray = cv2.cvtColor(depth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = depth_image
        
        depth = gray.astype(np.float64)
        
        sigma = 30
        smooth_surface = gaussian_filter(depth, sigma=sigma)
        
        corrected = depth - smooth_surface
        
        corrected = corrected - corrected.min()
        max_val = corrected.max()
        if max_val > 0:
            corrected = (corrected / max_val * 255).astype(np.uint8)
        else:
            corrected = np.zeros_like(gray, dtype=np.uint8)
        
        return corrected
