import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config


class Visualizer:
    def __init__(self,
                 figsize: Tuple[int, int] = Config.VISUALIZATION_FIGSIZE,
                 dpi: int = Config.VISUALIZATION_DPI):
        self.figsize = figsize
        self.dpi = dpi
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
    
    def show_preprocessing_steps(self,
                                  preprocessing_result: Dict[str, Any],
                                  title: str = "图像预处理流程",
                                  save_path: Optional[str] = None) -> plt.Figure:
        history = preprocessing_result.get('history', {})
        
        images = []
        titles = []
        
        if 'original' in history:
            images.append(history['original'])
            titles.append('原始图像')
        
        if 'grayscale' in history:
            images.append(history['grayscale'])
            titles.append('灰度化')
        
        if 'denoised' in history:
            images.append(history['denoised'])
            titles.append('去噪后')
        
        if 'enhanced' in history:
            images.append(history['enhanced'])
            titles.append('对比度增强')
        
        if 'binary' in history:
            images.append(history['binary'])
            titles.append('二值化')
        
        if 'edges' in history:
            images.append(history['edges'])
            titles.append('边缘检测')
        
        if 'hsv' in history:
            images.append(history['hsv'])
            titles.append('HSV转换')
        
        if 'h_channel' in history:
            images.append(history['h_channel'])
            titles.append('H通道')
        
        if 's_channel' in history:
            images.append(history['s_channel'])
            titles.append('S通道')
        
        if 'v_channel' in history:
            images.append(history['v_channel'])
            titles.append('V通道')
        
        n = len(images)
        if n == 0:
            raise ValueError("没有预处理结果可显示")
        
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize, dpi=self.dpi)
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for idx, (img, t) in enumerate(zip(images, titles)):
            if idx < len(axes):
                ax = axes[idx]
                if len(img.shape) == 3:
                    ax.imshow(img)
                else:
                    ax.imshow(img, cmap='gray')
                ax.set_title(t, fontsize=12)
                ax.axis('off')
        
        for idx in range(len(images), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def show_depth_processing(self,
                               depth_result: Dict[str, Any],
                               title: str = "深度图像处理流程",
                               save_path: Optional[str] = None) -> plt.Figure:
        history = depth_result.get('history', {})
        
        images = []
        titles = []
        cmaps = []
        
        if 'original_depth' in history:
            images.append(history['original_depth'])
            titles.append('原始深度图')
            cmaps.append('viridis')
        
        if 'normalized' in depth_result:
            images.append(depth_result['normalized'])
            titles.append('归一化深度')
            cmaps.append('viridis')
        
        if 'denoised' in depth_result:
            images.append(depth_result['denoised'])
            titles.append('去噪后深度')
            cmaps.append('viridis')
        
        if 'edges' in depth_result:
            images.append(depth_result['edges'])
            titles.append('深度边缘')
            cmaps.append('gray')
        
        if 'segmented' in depth_result:
            images.append(depth_result['segmented'])
            titles.append('深度分割')
            cmaps.append('viridis')
        
        if 'fused' in depth_result and depth_result['fused'] is not None:
            images.append(depth_result['fused'])
            titles.append('融合图像')
            cmaps.append('gray')
        
        n = len(images)
        if n == 0:
            raise ValueError("没有深度处理结果可显示")
        
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize, dpi=self.dpi)
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for idx, (img, t, cmap) in enumerate(zip(images, titles, cmaps)):
            if idx < len(axes):
                ax = axes[idx]
                if len(img.shape) == 3:
                    im = ax.imshow(img)
                else:
                    im = ax.imshow(img, cmap=cmap)
                ax.set_title(t, fontsize=12)
                ax.axis('off')
                
                if cmap == 'viridis' and len(img.shape) == 2:
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        for idx in range(len(images), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def show_decoding_process(self,
                               recognition_result: Dict[str, Any],
                               barcode_type: str = 'gray',
                               title: str = "解码过程",
                               save_path: Optional[str] = None) -> plt.Figure:
        history = recognition_result.get('history', {})
        
        fig = plt.figure(figsize=self.figsize, dpi=self.dpi)
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.2)
        
        ax1 = fig.add_subplot(gs[0, 0])
        if 'input' in history:
            if len(history['input'].shape) == 3:
                ax1.imshow(history['input'])
            else:
                ax1.imshow(history['input'], cmap='gray')
        ax1.set_title('输入图像', fontsize=11)
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        if 'grayscale' in history:
            ax2.imshow(history['grayscale'], cmap='gray')
        ax2.set_title('灰度图', fontsize=11)
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        if 'denoised' in history:
            ax3.imshow(history['denoised'], cmap='gray')
        ax3.set_title('去噪后', fontsize=11)
        ax3.axis('off')
        
        ax4 = fig.add_subplot(gs[1, 0])
        if 'extracted_grid' in history:
            grid = history['extracted_grid']
            if len(grid.shape) == 3:
                ax4.imshow(grid)
            else:
                ax4.imshow(grid, cmap='gray')
        ax4.set_title('提取的模块网格', fontsize=11)
        ax4.axis('off')
        
        ax5 = fig.add_subplot(gs[1, 1])
        if 'data_modules' in history:
            data = history['data_modules']
            if isinstance(data, np.ndarray):
                if len(data.shape) == 1:
                    ax5.bar(range(min(len(data), 50)), data[:50], color='steelblue')
                    ax5.set_title('前50个数据模块值', fontsize=11)
                    ax5.set_xlabel('模块索引')
                    ax5.set_ylabel('灰度值/深度值')
                else:
                    ax5.imshow(data, cmap='gray')
                    ax5.set_title('数据模块', fontsize=11)
        
        ax6 = fig.add_subplot(gs[1, 2])
        if 'binary_data' in history:
            binary = history['binary_data']
            if len(binary) > 0:
                binary_vis = np.array([int(b) for b in binary[:100]])
                binary_vis = binary_vis.reshape(10, 10)
                ax6.imshow(binary_vis, cmap='binary', aspect='auto')
                ax6.set_title('二进制数据(前100位)', fontsize=11)
                ax6.set_xticks([])
                ax6.set_yticks([])
        
        ax7 = fig.add_subplot(gs[2, :])
        decoded_text = recognition_result.get('decoded_data', '')
        ax7.text(0.5, 0.7, f'解码结果:', fontsize=14, ha='center', fontweight='bold')
        ax7.text(0.5, 0.4, f'"{decoded_text}"', fontsize=16, ha='center', color='darkblue')
        ax7.text(0.5, 0.1, f'模块大小: {recognition_result.get("module_size", "N/A")} | '
                            f'置信度: {recognition_result.get("confidence", "N/A")}',
                fontsize=10, ha='center')
        ax7.axis('off')
        ax7.set_frame_on(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def show_point_cloud_3d(self,
                              point_cloud: np.ndarray,
                              title: str = "3D点云可视化",
                              save_path: Optional[str] = None,
                              sample_ratio: float = 0.1) -> plt.Figure:
        if len(point_cloud.shape) != 2 or point_cloud.shape[1] < 3:
            raise ValueError("点云格式不正确，应为Nx3或Nx4数组")
        
        n_points = len(point_cloud)
        sample_size = int(n_points * sample_ratio)
        if sample_size > 0:
            indices = np.random.choice(n_points, sample_size, replace=False)
            sampled = point_cloud[indices]
        else:
            sampled = point_cloud
        
        x = sampled[:, 0]
        y = sampled[:, 1]
        z = sampled[:, 2]
        
        if sampled.shape[1] >= 4:
            colors = sampled[:, 3] / 255.0
        else:
            colors = z / z.max() if z.max() > 0 else np.ones_like(z)
        
        fig = plt.figure(figsize=(12, 10), dpi=self.dpi)
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        scatter = ax1.scatter(x, y, z, c=colors, cmap='viridis', s=2, alpha=0.6)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title('3D视图', fontsize=12)
        plt.colorbar(scatter, ax=ax1, label='强度/深度')
        
        ax2 = fig.add_subplot(2, 2, 2)
        scatter2 = ax2.scatter(x, y, c=colors, cmap='viridis', s=2, alpha=0.6)
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_title('俯视图 (Z=常数)', fontsize=12)
        plt.colorbar(scatter2, ax=ax2, label='强度/深度')
        
        ax3 = fig.add_subplot(2, 2, 3)
        scatter3 = ax3.scatter(x, z, c=colors, cmap='viridis', s=2, alpha=0.6)
        ax3.set_xlabel('X')
        ax3.set_ylabel('Z')
        ax3.set_title('侧视图 (Y=常数)', fontsize=12)
        plt.colorbar(scatter3, ax=ax3, label='强度/深度')
        
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.hist(z, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax4.set_xlabel('深度值')
        ax4.set_ylabel('点数')
        ax4.set_title('深度分布直方图', fontsize=12)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def show_barcode_comparison(self,
                                  original_image: np.ndarray,
                                  generated_image: np.ndarray,
                                  decoded_data: str,
                                  original_data: str,
                                  title: str = "条码生成与识别对比",
                                  save_path: Optional[str] = None) -> plt.Figure:
        fig = plt.figure(figsize=(14, 8), dpi=self.dpi)
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        gs = fig.add_gridspec(2, 3, height_ratios=[3, 1], hspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, 0])
        if len(original_image.shape) == 3:
            ax1.imshow(original_image)
        else:
            ax1.imshow(original_image, cmap='gray')
        ax1.set_title('原始条码图像', fontsize=12)
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        if len(generated_image.shape) == 3:
            ax2.imshow(generated_image)
        else:
            ax2.imshow(generated_image, cmap='gray')
        ax2.set_title('生成/处理后条码', fontsize=12)
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        if len(original_image.shape) == 3 and len(generated_image.shape) == 3:
            diff = np.abs(original_image.astype(np.int16) - generated_image.astype(np.int16))
            diff = np.mean(diff, axis=2).astype(np.uint8)
        else:
            if len(original_image.shape) == 3:
                orig_gray = 0.299 * original_image[..., 0] + 0.587 * original_image[..., 1] + 0.114 * original_image[..., 2]
            else:
                orig_gray = original_image
            if len(generated_image.shape) == 3:
                gen_gray = 0.299 * generated_image[..., 0] + 0.587 * generated_image[..., 1] + 0.114 * generated_image[..., 2]
            else:
                gen_gray = generated_image
            diff = np.abs(orig_gray.astype(np.int16) - gen_gray.astype(np.int16)).astype(np.uint8)
        
        im = ax3.imshow(diff, cmap='hot', vmin=0, vmax=50)
        ax3.set_title('差异图像', fontsize=12)
        ax3.axis('off')
        plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label='差异值')
        
        ax4 = fig.add_subplot(gs[1, :])
        
        is_correct = decoded_data == original_data
        
        ax4.text(0.1, 0.7, f'原始数据: "{original_data}"', fontsize=12, ha='left')
        ax4.text(0.1, 0.4, f'解码数据: "{decoded_data}"', fontsize=12, ha='left')
        
        status_color = 'green' if is_correct else 'red'
        status_text = '识别成功 ✓' if is_correct else '识别失败 ✗'
        ax4.text(0.5, 0.1, status_text, fontsize=14, ha='center', 
                color=status_color, fontweight='bold')
        
        if is_correct:
            accuracy = 100.0
        else:
            min_len = min(len(original_data), len(decoded_data))
            correct_chars = sum(1 for i in range(min_len) if original_data[i] == decoded_data[i])
            accuracy = (correct_chars / max(len(original_data), 1)) * 100
        
        ax4.text(0.9, 0.1, f'准确率: {accuracy:.1f}%', fontsize=12, ha='right')
        
        ax4.axis('off')
        ax4.set_frame_on(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def show_all_steps_demo(self,
                              original_image: np.ndarray,
                              preprocessing_result: Dict[str, Any],
                              recognition_result: Dict[str, Any],
                              barcode_type: str = 'gray',
                              title: str = "完整识别流程演示",
                              save_path: Optional[str] = None) -> plt.Figure:
        fig = plt.figure(figsize=(16, 12), dpi=self.dpi)
        fig.suptitle(title, fontsize=18, fontweight='bold')
        
        gs = fig.add_gridspec(4, 4, hspace=0.4, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, 0])
        if len(original_image.shape) == 3:
            ax1.imshow(original_image)
        else:
            ax1.imshow(original_image, cmap='gray')
        ax1.set_title('1. 原始图像', fontsize=11, fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        pre_hist = preprocessing_result.get('history', {})
        if 'grayscale' in pre_hist:
            ax2.imshow(pre_hist['grayscale'], cmap='gray')
        ax2.set_title('2. 灰度化', fontsize=11, fontweight='bold')
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        if 'denoised' in preprocessing_result:
            ax3.imshow(preprocessing_result['denoised'], cmap='gray')
        ax3.set_title('3. 去噪', fontsize=11, fontweight='bold')
        ax3.axis('off')
        
        ax4 = fig.add_subplot(gs[0, 3])
        if 'enhanced' in preprocessing_result:
            ax4.imshow(preprocessing_result['enhanced'], cmap='gray')
        ax4.set_title('4. 对比度增强', fontsize=11, fontweight='bold')
        ax4.axis('off')
        
        ax5 = fig.add_subplot(gs[1, 0])
        if 'binary' in preprocessing_result:
            ax5.imshow(preprocessing_result['binary'], cmap='gray')
        ax5.set_title('5. 二值化', fontsize=11, fontweight='bold')
        ax5.axis('off')
        
        ax6 = fig.add_subplot(gs[1, 1])
        if 'edges' in preprocessing_result:
            ax6.imshow(preprocessing_result['edges'], cmap='gray')
        ax6.set_title('6. 边缘检测', fontsize=11, fontweight='bold')
        ax6.axis('off')
        
        rec_hist = recognition_result.get('history', {})
        ax7 = fig.add_subplot(gs[1, 2])
        if 'extracted_grid' in rec_hist:
            grid = rec_hist['extracted_grid']
            if len(grid.shape) == 3:
                ax7.imshow(grid)
            else:
                ax7.imshow(grid, cmap='gray')
        ax7.set_title('7. 模块网格提取', fontsize=11, fontweight='bold')
        ax7.axis('off')
        
        ax8 = fig.add_subplot(gs[1, 3])
        if 'finder_patterns' in recognition_result:
            patterns = recognition_result['finder_patterns']
            if 'extracted_grid' in rec_hist:
                grid = rec_hist['extracted_grid']
                if len(grid.shape) == 3:
                    ax8.imshow(grid)
                else:
                    ax8.imshow(grid, cmap='gray')
                
                for (i, j) in patterns[:5]:
                    rect = Rectangle((j - 1.5, i - 1.5), 3, 3, linewidth=2, 
                                    edgecolor='red', facecolor='none', linestyle='--')
                    ax8.add_patch(rect)
        ax8.set_title('8. 定位图案检测', fontsize=11, fontweight='bold')
        ax8.axis('off')
        
        ax9 = fig.add_subplot(gs[2, :2])
        if 'data_modules' in rec_hist:
            data = rec_hist['data_modules']
            if isinstance(data, np.ndarray) and len(data.shape) == 1:
                ax9.bar(range(min(len(data), 100)), data[:100], color='steelblue', edgecolor='black', alpha=0.7)
                ax9.set_title('9. 数据模块值分布 (前100个)', fontsize=11, fontweight='bold')
                ax9.set_xlabel('模块索引')
                ax9.set_ylabel('值')
                ax9.grid(True, alpha=0.3)
        
        ax10 = fig.add_subplot(gs[2, 2:])
        if 'binary_data' in rec_hist:
            binary = rec_hist['binary_data']
            if len(binary) > 0:
                binary_vis = np.array([int(b) for b in binary[:min(200, len(binary))]])
                n_cols = 20
                n_rows = (len(binary_vis) + n_cols - 1) // n_cols
                binary_vis_padded = np.zeros(n_rows * n_cols, dtype=np.int32)
                binary_vis_padded[:len(binary_vis)] = binary_vis
                binary_vis_padded = binary_vis_padded.reshape(n_rows, n_cols)
                ax10.imshow(binary_vis_padded, cmap='binary', aspect='auto')
                ax10.set_title('10. 二进制数据可视化', fontsize=11, fontweight='bold')
                ax10.set_xticks([])
                ax10.set_yticks([])
        
        ax11 = fig.add_subplot(gs[3, :])
        decoded_text = recognition_result.get('decoded_data', '')
        ax11.text(0.5, 0.7, '最终解码结果', fontsize=16, ha='center', fontweight='bold')
        ax11.text(0.5, 0.4, f'"{decoded_text}"', fontsize=20, ha='center', color='darkblue', fontweight='bold')
        
        info_text = f'条码类型: {barcode_type} | '
        info_text += f'模块大小: {recognition_result.get("module_size", "N/A")} | '
        if 'confidence' in recognition_result:
            info_text += f'置信度: {recognition_result["confidence"]:.2%}'
        ax11.text(0.5, 0.1, info_text, fontsize=12, ha='center', color='gray')
        
        ax11.axis('off')
        ax11.set_frame_on(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def show(self, fig: Optional[plt.Figure] = None) -> None:
        plt.show()
    
    def save_figure(self, fig: plt.Figure, save_path: str, dpi: Optional[int] = None) -> None:
        if dpi is None:
            dpi = self.dpi
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    
    def close_all(self) -> None:
        plt.close('all')
