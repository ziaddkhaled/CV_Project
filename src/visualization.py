"""
Visualization utilities for keypoint detection comparison
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import Optional


def visualize_keypoints(
    image: np.ndarray,
    keypoints: np.ndarray,
    title: str = "Detected Keypoints",
    color: tuple = (0, 255, 0),
    radius: int = 3,
    save_path: Optional[str] = None,
    show: bool = True
) -> np.ndarray:
    """
    Visualize keypoints on an image.
    """
    if len(image.shape) == 2:
        vis_image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        vis_image = image.copy()
    
    for x, y in keypoints:
        cv2.circle(vis_image, (int(x), int(y)), radius, color, -1)
    
    if show or save_path:
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
        plt.title(f"{title} (Count: {len(keypoints)})")
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
        if show:
            plt.show()
        plt.close()
    
    return vis_image


def visualize_sift_keypoints(
    image: np.ndarray,
    keypoints_raw: list,
    title: str = "SIFT Keypoints",
    save_path: Optional[str] = None,
    show: bool = True
) -> np.ndarray:
    """
    Visualize SIFT keypoints with scale and orientation.
    """
    if len(image.shape) == 2:
        vis_image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        vis_image = image.copy()
    
    vis_image = cv2.drawKeypoints(
        vis_image,
        keypoints_raw,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    
    if show or save_path:
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
        plt.title(f"{title} (Count: {len(keypoints_raw)})")
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
        if show:
            plt.show()
        plt.close()
    
    return vis_image


def visualize_sift_properties(
    keypoints_raw: list,
    title: str = "SIFT Keypoint Properties",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize SIFT keypoint property distributions.
    """
    if len(keypoints_raw) == 0:
        print("No keypoints to visualize")
        return
    
    scales = np.array([kp.size for kp in keypoints_raw])
    orientations = np.array([kp.angle for kp in keypoints_raw])
    responses = np.array([kp.response for kp in keypoints_raw])
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].hist(scales, bins=30, color='steelblue', edgecolor='black')
    axes[0].set_xlabel('Scale (size)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Scale Distribution')
    
    axes[1].hist(orientations, bins=36, range=(0, 360), color='coral', edgecolor='black')
    axes[1].set_xlabel('Orientation (degrees)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Orientation Distribution')
    
    axes[2].hist(responses, bins=30, color='seagreen', edgecolor='black')
    axes[2].set_xlabel('Response')
    axes[2].set_ylabel('Count')
    axes[2].set_title('Response Distribution')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_harris_intermediates(
    intermediates: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize intermediate results from Harris detection.
    """
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    plots = [
        ('Ix (Gradient X)', intermediates['Ix'], 'gray'),
        ('Iy (Gradient Y)', intermediates['Iy'], 'gray'),
        ('Ixx', intermediates['Ixx'], 'hot'),
        ('Iyy', intermediates['Iyy'], 'hot'),
        ('Ixy', intermediates['Ixy'], 'hot'),
        ('Harris Response R', intermediates['response'], 'hot'),
        ('After NMS', intermediates['response_nms'], 'hot'),
        ('Corners Mask', intermediates['corners_mask'].astype(float), 'gray')
    ]
    
    for ax, (title, data, cmap) in zip(axes.flat, plots):
        im = ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_parameter_study(
    results: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize the effects of different parameters.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    k_vals = list(results['k_variation'].keys())
    k_counts = [results['k_variation'][k]['count'] for k in k_vals]
    axes[0].bar([str(k) for k in k_vals], k_counts, color='steelblue')
    axes[0].set_xlabel('k parameter')
    axes[0].set_ylabel('Keypoint Count')
    axes[0].set_title('Effect of k Parameter')
    
    thresh_vals = list(results['threshold_variation'].keys())
    thresh_counts = [results['threshold_variation'][t]['count'] for t in thresh_vals]
    axes[1].bar([str(t) for t in thresh_vals], thresh_counts, color='coral')
    axes[1].set_xlabel('Threshold Ratio')
    axes[1].set_ylabel('Keypoint Count')
    axes[1].set_title('Effect of Threshold')
    
    ws_vals = list(results['window_variation'].keys())
    ws_counts = [results['window_variation'][ws]['count'] for ws in ws_vals]
    axes[2].bar([str(ws) for ws in ws_vals], ws_counts, color='seagreen')
    axes[2].set_xlabel('Window Size')
    axes[2].set_ylabel('Keypoint Count')
    axes[2].set_title('Effect of Window Size')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def compare_detectors_visual(
    image: np.ndarray,
    harris_kps: np.ndarray,
    sift_kps: np.ndarray,
    title: str = "Harris vs SIFT Comparison",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Side-by-side comparison of Harris and SIFT keypoints.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    if len(image.shape) == 2:
        display_img = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    else:
        display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    harris_img = display_img.copy()
    for x, y in harris_kps:
        cv2.circle(harris_img, (int(x), int(y)), 3, (255, 0, 0), -1)
    axes[0].imshow(harris_img)
    axes[0].set_title(f'Harris Corners ({len(harris_kps)})')
    axes[0].axis('off')
    
    sift_img = display_img.copy()
    for x, y in sift_kps:
        cv2.circle(sift_img, (int(x), int(y)), 3, (0, 255, 0), -1)
    axes[1].imshow(sift_img)
    axes[1].set_title(f'SIFT Keypoints ({len(sift_kps)})')
    axes[1].axis('off')
    
    overlay_img = display_img.copy()
    for x, y in harris_kps:
        cv2.circle(overlay_img, (int(x), int(y)), 3, (255, 0, 0), -1)
    for x, y in sift_kps:
        cv2.circle(overlay_img, (int(x), int(y)), 3, (0, 255, 0), -1)
    axes[2].imshow(overlay_img)
    axes[2].set_title('Overlay (Red=Harris, Green=SIFT)')
    axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_robustness_curve(
    levels: list,
    harris_values: list,
    sift_values: list,
    transform_type: str,
    ylabel: str = "Keypoint Count (%)",
    title: str = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize robustness curves for Harris vs SIFT.
    """
    transform_labels = {
        'scale': 'Scale Factor',
        'rotation': 'Rotation Angle (degrees)',
        'blur': 'Blur Sigma',
        'noise': 'Noise Level',
        'illumination': 'Brightness Factor'
    }
    
    transform_titles = {
        'scale': 'Robustness to Scale Changes',
        'rotation': 'Robustness to Rotation',
        'blur': 'Robustness to Blur',
        'noise': 'Robustness to Noise',
        'illumination': 'Robustness to Illumination Changes'
    }
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(levels, harris_values, 'b-o', linewidth=2, markersize=8, label='Harris')
    plt.plot(levels, sift_values, 'g-s', linewidth=2, markersize=8, label='SIFT')
    
    plt.xlabel(transform_labels.get(transform_type, transform_type), fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title or transform_titles.get(transform_type, f'Robustness: {transform_type}'), fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_keypoint_comparison_bar(
    image_names: list,
    harris_counts: list,
    sift_counts: list,
    title: str = "Keypoint Count Comparison",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Bar chart comparing Harris and SIFT keypoint counts.
    """
    x = np.arange(len(image_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width/2, harris_counts, width, label='Harris', color='steelblue')
    bars2 = ax.bar(x + width/2, sift_counts, width, label='SIFT', color='coral')
    
    ax.set_xlabel('Image', fontsize=12)
    ax.set_ylabel('Keypoint Count', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(image_names, rotation=45, ha='right')
    ax.legend()
    
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    
    add_labels(bars1)
    add_labels(bars2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_transformation_samples(
    original: np.ndarray,
    samples: list,
    transform_type: str,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize samples of transformed images.
    """
    n_samples = len(samples)
    fig, axes = plt.subplots(1, n_samples, figsize=(4 * n_samples, 4))
    
    if n_samples == 1:
        axes = [axes]
    
    transform_labels = {
        'scale': 'Scale',
        'rotation': 'Rotation',
        'blur': 'Blur σ',
        'noise': 'Noise',
        'illumination': 'Brightness'
    }
    
    for ax, (level, img) in zip(axes, samples):
        if len(img.shape) == 2:
            ax.imshow(img, cmap='gray')
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f'{transform_labels.get(transform_type, transform_type)} = {level}')
        ax.axis('off')
    
    plt.suptitle(f'{transform_type.capitalize()} Transformation Samples', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_all_robustness_curves(
    results: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize all robustness curves in a single figure.
    """
    transform_types = list(results.keys())
    n_transforms = len(transform_types)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    transform_labels = {
        'scale': 'Scale Factor',
        'rotation': 'Rotation (degrees)',
        'blur': 'Blur Sigma',
        'noise': 'Noise Level',
        'illumination': 'Brightness Factor'
    }
    
    transform_titles = {
        'scale': 'Scale Robustness',
        'rotation': 'Rotation Robustness',
        'blur': 'Blur Robustness',
        'noise': 'Noise Robustness',
        'illumination': 'Illumination Robustness'
    }
    
    for i, transform_type in enumerate(transform_types):
        ax = axes[i]
        data = results[transform_type]
        
        ax.plot(data['levels'], data['harris_normalized'], 'b-o', 
                linewidth=2, markersize=6, label='Harris')
        ax.plot(data['levels'], data['sift_normalized'], 'g-s', 
                linewidth=2, markersize=6, label='SIFT')
        
        ax.set_xlabel(transform_labels.get(transform_type, transform_type))
        ax.set_ylabel('Keypoints (%)')
        ax.set_title(transform_titles.get(transform_type, transform_type))
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    if n_transforms < len(axes):
        for j in range(n_transforms, len(axes)):
            axes[j].set_visible(False)
    
    plt.suptitle('Robustness Analysis: Harris vs SIFT', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_keypoint_distribution(
    image: np.ndarray,
    harris_kps: np.ndarray,
    sift_kps: np.ndarray,
    title: str = "Keypoint Spatial Distribution",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize spatial distribution of keypoints using scatter plots.
    
    Args:
        image: Original image
        harris_kps: Harris keypoints (Nx2)
        sift_kps: SIFT keypoints (Nx2)
        title: Plot title
        save_path: Path to save figure
        show: Whether to display
    """
    height, width = image.shape[:2]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Harris scatter plot
    axes[0].set_xlim(0, width)
    axes[0].set_ylim(height, 0)  # Invert y-axis to match image coordinates
    if len(harris_kps) > 0:
        axes[0].scatter(harris_kps[:, 0], harris_kps[:, 1], c='blue', s=5, alpha=0.5)
    axes[0].set_title(f'Harris Distribution ({len(harris_kps)} points)')
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    
    # SIFT scatter plot
    axes[1].set_xlim(0, width)
    axes[1].set_ylim(height, 0)
    if len(sift_kps) > 0:
        axes[1].scatter(sift_kps[:, 0], sift_kps[:, 1], c='green', s=5, alpha=0.5)
    axes[1].set_title(f'SIFT Distribution ({len(sift_kps)} points)')
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)
    
    # Overlay
    axes[2].set_xlim(0, width)
    axes[2].set_ylim(height, 0)
    if len(harris_kps) > 0:
        axes[2].scatter(harris_kps[:, 0], harris_kps[:, 1], c='blue', s=5, alpha=0.5, label='Harris')
    if len(sift_kps) > 0:
        axes[2].scatter(sift_kps[:, 0], sift_kps[:, 1], c='green', s=5, alpha=0.5, label='SIFT')
    axes[2].set_title('Overlay')
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    axes[2].set_aspect('equal')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_keypoint_heatmap(
    image: np.ndarray,
    harris_kps: np.ndarray,
    sift_kps: np.ndarray,
    title: str = "Keypoint Density Heatmap",
    grid_size: int = 20,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize keypoint density as heatmaps.
    
    Args:
        image: Original image
        harris_kps: Harris keypoints (Nx2)
        sift_kps: SIFT keypoints (Nx2)
        title: Plot title
        grid_size: Number of grid cells per dimension
        save_path: Path to save figure
        show: Whether to display
    """
    height, width = image.shape[:2]
    
    # Create density grids
    harris_grid = np.zeros((grid_size, grid_size))
    sift_grid = np.zeros((grid_size, grid_size))
    
    cell_h = height / grid_size
    cell_w = width / grid_size
    
    for x, y in harris_kps:
        gx = min(int(x / cell_w), grid_size - 1)
        gy = min(int(y / cell_h), grid_size - 1)
        harris_grid[gy, gx] += 1
    
    for x, y in sift_kps:
        gx = min(int(x / cell_w), grid_size - 1)
        gy = min(int(y / cell_h), grid_size - 1)
        sift_grid[gy, gx] += 1
    
    # Normalize
    if harris_grid.max() > 0:
        harris_grid = harris_grid / harris_grid.max()
    if sift_grid.max() > 0:
        sift_grid = sift_grid / sift_grid.max()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Harris heatmap
    im1 = axes[0].imshow(harris_grid, cmap='Blues', aspect='auto')
    axes[0].set_title(f'Harris Density')
    axes[0].set_xlabel('X (grid)')
    axes[0].set_ylabel('Y (grid)')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # SIFT heatmap
    im2 = axes[1].imshow(sift_grid, cmap='Greens', aspect='auto')
    axes[1].set_title(f'SIFT Density')
    axes[1].set_xlabel('X (grid)')
    axes[1].set_ylabel('Y (grid)')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Difference heatmap
    diff_grid = sift_grid - harris_grid
    im3 = axes[2].imshow(diff_grid, cmap='RdBu', aspect='auto', vmin=-1, vmax=1)
    axes[2].set_title('Difference (SIFT - Harris)')
    axes[2].set_xlabel('X (grid)')
    axes[2].set_ylabel('Y (grid)')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_quadrant_distribution(
    distribution_results: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize quadrant distribution comparison across all images.
    
    Args:
        distribution_results: Dictionary with distribution analysis per image
        save_path: Path to save figure
        show: Whether to display
    """
    image_names = list(distribution_results.keys())
    n_images = len(image_names)
    
    fig, axes = plt.subplots(2, n_images, figsize=(4 * n_images, 8))
    
    quadrant_labels = ['TL', 'TR', 'BL', 'BR']
    
    for i, img_name in enumerate(image_names):
        harris_q = distribution_results[img_name]['harris']['quadrant_distribution']
        sift_q = distribution_results[img_name]['sift']['quadrant_distribution']
        
        x = np.arange(4)
        width = 0.35
        
        # Harris
        axes[0, i].bar(x, harris_q, width, color='steelblue')
        axes[0, i].set_xticks(x)
        axes[0, i].set_xticklabels(quadrant_labels)
        axes[0, i].set_ylabel('Percentage')
        axes[0, i].set_title(f'Harris - {img_name}')
        axes[0, i].set_ylim(0, 50)
        
        # SIFT
        axes[1, i].bar(x, sift_q, width, color='coral')
        axes[1, i].set_xticks(x)
        axes[1, i].set_xticklabels(quadrant_labels)
        axes[1, i].set_ylabel('Percentage')
        axes[1, i].set_title(f'SIFT - {img_name}')
        axes[1, i].set_ylim(0, 50)
    
    plt.suptitle('Quadrant Distribution Comparison', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_coverage_comparison(
    distribution_results: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize coverage comparison bar chart.
    
    Args:
        distribution_results: Dictionary with distribution analysis per image
        save_path: Path to save figure
        show: Whether to display
    """
    image_names = list(distribution_results.keys())
    harris_coverage = [distribution_results[n]['harris']['coverage'] for n in image_names]
    sift_coverage = [distribution_results[n]['sift']['coverage'] for n in image_names]
    
    x = np.arange(len(image_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width/2, harris_coverage, width, label='Harris', color='steelblue')
    bars2 = ax.bar(x + width/2, sift_coverage, width, label='SIFT', color='coral')
    
    ax.set_xlabel('Image', fontsize=12)
    ax.set_ylabel('Coverage (%)', fontsize=12)
    ax.set_title('Image Coverage Comparison: Harris vs SIFT', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(image_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 100)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_keypoint_matches(
    img1: np.ndarray,
    img2: np.ndarray,
    kps1: list,
    kps2: list,
    matches: list,
    title: str = "Keypoint Matches",
    max_matches: int = 50,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize keypoint matches between two images.
    
    Args:
        img1: First image
        img2: Second image
        kps1: Keypoints from first image (cv2.KeyPoint list)
        kps2: Keypoints from second image (cv2.KeyPoint list)
        matches: List of cv2.DMatch objects
        title: Plot title
        max_matches: Maximum number of matches to display
        save_path: Path to save figure
        show: Whether to display
    """
    # Limit matches for cleaner visualization
    matches_to_draw = matches[:max_matches] if len(matches) > max_matches else matches
    
    # Draw matches
    match_img = cv2.drawMatches(
        img1, kps1,
        img2, kps2,
        matches_to_draw,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    
    plt.figure(figsize=(16, 8))
    plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
    plt.title(f"{title} ({len(matches)} matches)")
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_matching_robustness_curve(
    levels: list,
    harris_ratios: list,
    sift_ratios: list,
    transform_type: str,
    title: str = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize matching rate curves for Harris vs SIFT.
    
    Args:
        levels: Transformation levels
        harris_ratios: Harris matching rates
        sift_ratios: SIFT matching rates
        transform_type: Type of transformation
        title: Plot title
        save_path: Path to save figure
        show: Whether to display
    """
    transform_labels = {
        'scale': 'Scale Factor',
        'rotation': 'Rotation Angle (degrees)',
        'blur': 'Blur Sigma',
        'noise': 'Noise Level',
        'illumination': 'Brightness Factor'
    }
    
    transform_titles = {
        'scale': 'Matching Robustness to Scale',
        'rotation': 'Matching Robustness to Rotation',
        'blur': 'Matching Robustness to Blur',
        'noise': 'Matching Robustness to Noise',
        'illumination': 'Matching Robustness to Illumination'
    }
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(levels, harris_ratios, 'b-o', linewidth=2, markersize=8, label='Harris')
    plt.plot(levels, sift_ratios, 'g-s', linewidth=2, markersize=8, label='SIFT')
    
    plt.xlabel(transform_labels.get(transform_type, transform_type), fontsize=12)
    plt.ylabel('Matching Rate (%)', fontsize=12)
    plt.title(title or transform_titles.get(transform_type, f'Matching: {transform_type}'), fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()


def visualize_all_matching_curves(
    matching_results: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize all matching robustness curves in a single figure.
    
    Args:
        matching_results: Aggregated matching results
        save_path: Path to save figure
        show: Whether to display
    """
    transform_types = list(matching_results.keys())
    n_transforms = len(transform_types)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    transform_labels = {
        'scale': 'Scale Factor',
        'rotation': 'Rotation (degrees)',
        'blur': 'Blur Sigma',
        'noise': 'Noise Level',
        'illumination': 'Brightness Factor'
    }
    
    transform_titles = {
        'scale': 'Scale Matching',
        'rotation': 'Rotation Matching',
        'blur': 'Blur Matching',
        'noise': 'Noise Matching',
        'illumination': 'Illumination Matching'
    }
    
    for i, transform_type in enumerate(transform_types):
        ax = axes[i]
        data = matching_results[transform_type]
        
        ax.plot(data['levels'], data['harris_avg_ratios'], 'b-o',
                linewidth=2, markersize=6, label='Harris')
        ax.plot(data['levels'], data['sift_avg_ratios'], 'g-s',
                linewidth=2, markersize=6, label='SIFT')
        
        ax.set_xlabel(transform_labels.get(transform_type, transform_type))
        ax.set_ylabel('Match Rate (%)')
        ax.set_title(transform_titles.get(transform_type, transform_type))
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    if n_transforms < len(axes):
        for j in range(n_transforms, len(axes)):
            axes[j].set_visible(False)
    
    plt.suptitle('Keypoint Matching Analysis: Harris vs SIFT', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    plt.close()
    