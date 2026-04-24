import numpy as np
from typing import Tuple, Optional, List, Dict, Any
import sys
import os

try:
    import cv2
except ImportError:
    raise ImportError(
        "缺少依赖库 'opencv-python'。请运行: pip install opencv-python"
    )

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def validate_image(image: Any, param_name: str = "image") -> None:
    if image is None:
        raise ValueError(f"{param_name} 不能为 None")
    
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{param_name} 必须是 numpy.ndarray 类型，当前类型: {type(image)}")
    
    if image.size == 0:
        raise ValueError(f"{param_name} 不能为空数组")


class ImageCorrector:
    def __init__(self, debug: bool = False):
        self.debug = debug
        self.processing_history: Dict[str, Any] = {}
    
    def correct_perspective(self, 
                             image: np.ndarray,
                             corners: Optional[List[Tuple[float, float]]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        validate_image(image)
        
        self.processing_history = {}
        self.processing_history['original'] = image.copy()
        
        if corners is None:
            corners = self._detect_barcode_corners(image)
        
        if len(corners) != 4:
            return image, {'status': 'failed', 'reason': '无法检测到4个角点'}
        
        ordered_corners = self._order_points(np.array(corners, dtype=np.float32))
        self.processing_history['detected_corners'] = ordered_corners.tolist()
        
        corrected_image, transform_info = self._warp_perspective(image, ordered_corners)
        self.processing_history['corrected'] = corrected_image.copy()
        self.processing_history['transform_info'] = transform_info
        
        return corrected_image, {'status': 'success', 'corners': ordered_corners.tolist()}
    
    def correct_rotation(self, 
                         image: np.ndarray,
                         angle: Optional[float] = None) -> Tuple[np.ndarray, float]:
        validate_image(image)
        
        if angle is None:
            angle = self._estimate_rotation_angle(image)
        
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        if len(image.shape) == 3:
            rotated = cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        else:
            rotated = cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        
        return rotated, angle
    
    def _detect_barcode_corners(self, image: np.ndarray) -> List[Tuple[float, float]]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return []
        
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        for contour in contours[:5]:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            
            if len(approx) == 4:
                corners = [(float(pt[0][0]), float(pt[0][1])) for pt in approx]
                return corners
        
        h, w = gray.shape
        return [(0, 0), (w-1, 0), (w-1, h-1), (0, h-1)]
    
    def _estimate_rotation_angle(self, image: np.ndarray) -> float:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        edges = cv2.Canny(blurred, 50, 150)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=50, maxLineGap=10)
        
        if lines is None:
            return 0.0
        
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            
            while angle > 45:
                angle -= 90
            while angle < -45:
                angle += 90
            
            angles.append(angle)
        
        if not angles:
            return 0.0
        
        return float(np.median(angles))
    
    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype=np.float32)
        
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect
    
    def _warp_perspective(self, 
                           image: np.ndarray, 
                           pts: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        (tl, tr, br, bl) = pts
        
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))
        
        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))
        
        if maxWidth < 10 or maxHeight < 10:
            h, w = image.shape[:2]
            return image.copy(), {'status': 'failed', 'reason': '检测到的区域太小'}
        
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(pts, dst)
        
        if len(image.shape) == 3:
            warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        else:
            warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        
        return warped, {
            'status': 'success',
            'width': maxWidth,
            'height': maxHeight,
            'transform_matrix': M.tolist()
        }
    
    def auto_correct(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        validate_image(image)
        
        result = {
            'rotation_corrected': False,
            'perspective_corrected': False,
            'rotation_angle': 0.0,
            'corners': None
        }
        
        processed = image.copy()
        h, w = image.shape[:2]
        
        angle = self._estimate_rotation_angle(processed)
        if abs(angle) > 2.0:
            processed, angle = self.correct_rotation(processed, angle)
            result['rotation_corrected'] = True
            result['rotation_angle'] = angle
        
        corners = self._detect_barcode_corners(processed)
        if len(corners) == 4:
            ordered_corners = self._order_points(np.array(corners, dtype=np.float32))
            tl, tr, br, bl = ordered_corners
            
            is_image_boundary = (
                abs(tl[0]) < 5 and abs(tl[1]) < 5 and
                abs(tr[0] - (w - 1)) < 5 and abs(tr[1]) < 5 and
                abs(br[0] - (w - 1)) < 5 and abs(br[1] - (h - 1)) < 5 and
                abs(bl[0]) < 5 and abs(bl[1] - (h - 1)) < 5
            )
            
            if not is_image_boundary:
                processed, persp_result = self.correct_perspective(processed, corners)
                if persp_result['status'] == 'success':
                    result['perspective_corrected'] = True
                    result['corners'] = persp_result.get('corners')
        
        return processed, result


class BarcodeLocator:
    def __init__(self):
        pass
    
    def find_barcodes(self, image: np.ndarray) -> List[Dict[str, Any]]:
        validate_image(image)
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        barcodes = []
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(binary, kernel, iterations=2)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < 100:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            aspect_ratio = float(w) / h
            if aspect_ratio < 0.2 or aspect_ratio > 5.0:
                continue
            
            barcode_region = image[y:y+h, x:x+w]
            
            barcodes.append({
                'x': x,
                'y': y,
                'width': w,
                'height': h,
                'area': area,
                'image': barcode_region,
                'bounding_box': (x, y, w, h)
            })
        
        return barcodes
    
    def extract_single_barcode(self, 
                                image: np.ndarray,
                                index: int = 0) -> Optional[np.ndarray]:
        barcodes = self.find_barcodes(image)
        
        if not barcodes:
            return None
        
        if index >= len(barcodes):
            return None
        
        return barcodes[index]['image']
