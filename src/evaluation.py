"""
Evaluation metrics and comparison logic for keypoint detectors
"""

import numpy as np
import cv2
from typing import Callable


def evaluate_robustness(
    image: np.ndarray,
    detector_func: Callable,
    transform_type: str,
    levels: list,
    apply_transform_func: Callable
) -> dict:
    """
    Evaluate detector robustness across transformation levels.
    """
    results = {
        'levels': levels,
        'keypoint_counts': [],
        'transform_type': transform_type
    }
    
    for level in levels:
        transformed = apply_transform_func(image, transform_type, level)
        keypoints = detector_func(transformed)[0]
        results['keypoint_counts'].append(len(keypoints))
    
    return results


def compute_robustness_metrics(baseline_count: int, counts: list) -> dict:
    """
    Compute robustness metrics from keypoint counts.
    """
    counts = np.array(counts)
    
    if baseline_count == 0:
        retention_rates = np.zeros_like(counts, dtype=float)
    else:
        retention_rates = counts / baseline_count
    
    return {
        'baseline_count': baseline_count,
        'min_count': int(counts.min()),
        'max_count': int(counts.max()),
        'mean_count': float(counts.mean()),
        'std_count': float(counts.std()),
        'retention_rates': retention_rates.tolist(),
        'mean_retention': float(retention_rates.mean()),
        'min_retention': float(retention_rates.min())
    }


def compare_detectors(
    image: np.ndarray,
    harris_func: Callable,
    sift_func: Callable,
    transform_type: str,
    levels: list,
    apply_transform_func: Callable
) -> dict:
    """
    Compare Harris and SIFT detectors across transformation levels.
    """
    harris_results = evaluate_robustness(
        image, harris_func, transform_type, levels, apply_transform_func
    )
    
    sift_results = evaluate_robustness(
        image, sift_func, transform_type, levels, apply_transform_func
    )
    
    if transform_type in ['scale', 'illumination']:
        baseline_idx = levels.index(1.0) if 1.0 in levels else 0
    else:
        baseline_idx = 0
    
    harris_baseline = harris_results['keypoint_counts'][baseline_idx]
    sift_baseline = sift_results['keypoint_counts'][baseline_idx]
    
    harris_metrics = compute_robustness_metrics(
        harris_baseline, harris_results['keypoint_counts']
    )
    sift_metrics = compute_robustness_metrics(
        sift_baseline, sift_results['keypoint_counts']
    )
    
    return {
        'transform_type': transform_type,
        'levels': levels,
        'harris': {
            'counts': harris_results['keypoint_counts'],
            'metrics': harris_metrics
        },
        'sift': {
            'counts': sift_results['keypoint_counts'],
            'metrics': sift_metrics
        }
    }


def run_full_evaluation(
    images: dict,
    harris_func: Callable,
    sift_func: Callable,
    apply_transform_func: Callable,
    transformation_levels: dict
) -> dict:
    """
    Run complete robustness evaluation on all images.
    """
    results = {
        'per_image': {},
        'aggregated': {}
    }
    
    for img_name, image in images.items():
        results['per_image'][img_name] = {}
        
        for transform_type, levels in transformation_levels.items():
            comparison = compare_detectors(
                image,
                harris_func,
                sift_func,
                transform_type,
                levels,
                apply_transform_func
            )
            results['per_image'][img_name][transform_type] = comparison
    
    for transform_type, levels in transformation_levels.items():
        harris_all_counts = []
        sift_all_counts = []
        
        for img_name in images.keys():
            harris_all_counts.append(
                results['per_image'][img_name][transform_type]['harris']['counts']
            )
            sift_all_counts.append(
                results['per_image'][img_name][transform_type]['sift']['counts']
            )
        
        harris_avg = np.mean(harris_all_counts, axis=0).tolist()
        sift_avg = np.mean(sift_all_counts, axis=0).tolist()
        
        if transform_type in ['scale', 'illumination']:
            baseline_idx = levels.index(1.0) if 1.0 in levels else 0
        else:
            baseline_idx = 0
        
        harris_baseline = harris_avg[baseline_idx] if harris_avg[baseline_idx] > 0 else 1
        sift_baseline = sift_avg[baseline_idx] if sift_avg[baseline_idx] > 0 else 1
        
        harris_normalized = [c / harris_baseline * 100 for c in harris_avg]
        sift_normalized = [c / sift_baseline * 100 for c in sift_avg]
        
        results['aggregated'][transform_type] = {
            'levels': levels,
            'harris_avg_counts': harris_avg,
            'sift_avg_counts': sift_avg,
            'harris_normalized': harris_normalized,
            'sift_normalized': sift_normalized
        }
    
    return results


def analyze_keypoint_distribution(
    keypoints: np.ndarray,
    image_shape: tuple
) -> dict:
    """
    Analyze spatial distribution of keypoints.
    """
    if len(keypoints) == 0:
        return {
            'count': 0,
            'centroid': (0, 0),
            'std_x': 0,
            'std_y': 0,
            'spread': 0,
            'quadrant_distribution': [0, 0, 0, 0],
            'coverage': 0
        }
    
    height, width = image_shape[:2]
    
    x_coords = keypoints[:, 0]
    y_coords = keypoints[:, 1]
    
    centroid_x = np.mean(x_coords)
    centroid_y = np.mean(y_coords)
    
    std_x = np.std(x_coords)
    std_y = np.std(y_coords)
    spread = np.sqrt(std_x**2 + std_y**2)
    
    mid_x, mid_y = width / 2, height / 2
    q1 = np.sum((x_coords < mid_x) & (y_coords < mid_y))
    q2 = np.sum((x_coords >= mid_x) & (y_coords < mid_y))
    q3 = np.sum((x_coords < mid_x) & (y_coords >= mid_y))
    q4 = np.sum((x_coords >= mid_x) & (y_coords >= mid_y))
    
    total = len(keypoints)
    quadrant_pct = [
        q1 / total * 100,
        q2 / total * 100,
        q3 / total * 100,
        q4 / total * 100
    ]
    
    grid_size = 10
    grid_h = height // grid_size
    grid_w = width // grid_size
    
    grid = np.zeros((grid_size, grid_size), dtype=bool)
    for x, y in keypoints:
        gx = min(int(x // grid_w), grid_size - 1)
        gy = min(int(y // grid_h), grid_size - 1)
        grid[gy, gx] = True
    
    coverage = np.sum(grid) / (grid_size * grid_size) * 100
    
    return {
        'count': len(keypoints),
        'centroid': (float(centroid_x), float(centroid_y)),
        'std_x': float(std_x),
        'std_y': float(std_y),
        'spread': float(spread),
        'quadrant_distribution': quadrant_pct,
        'coverage': float(coverage)
    }


def compare_distributions(
    harris_kps: np.ndarray,
    sift_kps: np.ndarray,
    image_shape: tuple
) -> dict:
    """
    Compare spatial distributions of Harris and SIFT keypoints.
    """
    harris_dist = analyze_keypoint_distribution(harris_kps, image_shape)
    sift_dist = analyze_keypoint_distribution(sift_kps, image_shape)
    
    return {
        'harris': harris_dist,
        'sift': sift_dist,
        'comparison': {
            'spread_ratio': sift_dist['spread'] / harris_dist['spread'] if harris_dist['spread'] > 0 else 0,
            'coverage_diff': sift_dist['coverage'] - harris_dist['coverage'],
            'more_spread': 'SIFT' if sift_dist['spread'] > harris_dist['spread'] else 'Harris',
            'better_coverage': 'SIFT' if sift_dist['coverage'] > harris_dist['coverage'] else 'Harris'
        }
    }


# ============================================================
# KEYPOINT MATCHING FUNCTIONS
# ============================================================

def compute_harris_descriptors(image: np.ndarray, keypoints: np.ndarray) -> tuple:
    """
    Compute SIFT descriptors at Harris keypoint locations.
    
    Harris doesn't have native descriptors, so we use SIFT descriptors
    computed at Harris keypoint locations for matching.
    
    Args:
        image: Input image
        keypoints: Nx2 array of (x, y) Harris keypoint coordinates
    
    Returns:
        keypoints_cv: List of cv2.KeyPoint objects
        descriptors: Descriptor array
    """
    if len(keypoints) == 0:
        return [], None
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Convert to cv2.KeyPoint objects
    keypoints_cv = [cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=10) for pt in keypoints]
    
    # Compute SIFT descriptors at Harris locations
    sift = cv2.SIFT_create()
    keypoints_cv, descriptors = sift.compute(gray, keypoints_cv)
    
    return keypoints_cv, descriptors


def match_keypoints(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_threshold: float = 0.75
) -> list:
    """
    Match keypoints using FLANN-based matcher with Lowe's ratio test.
    
    Args:
        desc1: Descriptors from image 1
        desc2: Descriptors from image 2
        ratio_threshold: Lowe's ratio test threshold
    
    Returns:
        List of good matches
    """
    if desc1 is None or desc2 is None:
        return []
    
    if len(desc1) < 2 or len(desc2) < 2:
        return []
    
    # FLANN parameters
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    try:
        matches = flann.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return []
    
    # Apply Lowe's ratio test
    good_matches = []
    for match in matches:
        if len(match) == 2:
            m, n = match
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)
    
    return good_matches


def evaluate_matching_robustness(
    image: np.ndarray,
    detector_func: Callable,
    transform_type: str,
    levels: list,
    apply_transform_func: Callable,
    is_harris: bool = False
) -> dict:
    """
    Evaluate keypoint matching robustness across transformations.
    
    Args:
        image: Original image
        detector_func: Detection function
        transform_type: Type of transformation
        levels: Transformation levels
        apply_transform_func: Function to apply transformation
        is_harris: Whether this is Harris detector (needs descriptor computation)
    
    Returns:
        Dictionary with matching results
    """
    results = {
        'levels': levels,
        'match_counts': [],
        'match_ratios': [],
        'transform_type': transform_type
    }
    
    # Detect keypoints in original image
    if is_harris:
        kps_orig, _, _ = detector_func(image)
        kps_cv_orig, desc_orig = compute_harris_descriptors(image, kps_orig)
        orig_count = len(kps_orig)
    else:
        kps_orig, kps_cv_orig, desc_orig = detector_func(image)
        orig_count = len(kps_orig)
    
    for level in levels:
        transformed = apply_transform_func(image, transform_type, level)
        
        # Detect keypoints in transformed image
        if is_harris:
            kps_trans, _, _ = detector_func(transformed)
            kps_cv_trans, desc_trans = compute_harris_descriptors(transformed, kps_trans)
        else:
            kps_trans, kps_cv_trans, desc_trans = detector_func(transformed)
        
        # Match keypoints
        matches = match_keypoints(desc_orig, desc_trans)
        
        match_count = len(matches)
        match_ratio = match_count / orig_count * 100 if orig_count > 0 else 0
        
        results['match_counts'].append(match_count)
        results['match_ratios'].append(match_ratio)
    
    return results


def run_matching_evaluation(
    images: dict,
    harris_func: Callable,
    sift_func: Callable,
    apply_transform_func: Callable,
    transformation_levels: dict
) -> dict:
    """
    Run complete matching evaluation on all images.
    
    Args:
        images: Dictionary of images
        harris_func: Harris detection function
        sift_func: SIFT detection function
        apply_transform_func: Transformation function
        transformation_levels: Dictionary of transformation levels
    
    Returns:
        Complete matching evaluation results
    """
    results = {
        'per_image': {},
        'aggregated': {}
    }
    
    for img_name, image in images.items():
        results['per_image'][img_name] = {}
        
        for transform_type, levels in transformation_levels.items():
            harris_matching = evaluate_matching_robustness(
                image, harris_func, transform_type, levels,
                apply_transform_func, is_harris=True
            )
            
            sift_matching = evaluate_matching_robustness(
                image, sift_func, transform_type, levels,
                apply_transform_func, is_harris=False
            )
            
            results['per_image'][img_name][transform_type] = {
                'harris': harris_matching,
                'sift': sift_matching
            }
    
    # Aggregate results
    for transform_type, levels in transformation_levels.items():
        harris_all_ratios = []
        sift_all_ratios = []
        harris_all_counts = []
        sift_all_counts = []
        
        for img_name in images.keys():
            harris_all_ratios.append(
                results['per_image'][img_name][transform_type]['harris']['match_ratios']
            )
            sift_all_ratios.append(
                results['per_image'][img_name][transform_type]['sift']['match_ratios']
            )
            harris_all_counts.append(
                results['per_image'][img_name][transform_type]['harris']['match_counts']
            )
            sift_all_counts.append(
                results['per_image'][img_name][transform_type]['sift']['match_counts']
            )
        
        results['aggregated'][transform_type] = {
            'levels': levels,
            'harris_avg_ratios': np.mean(harris_all_ratios, axis=0).tolist(),
            'sift_avg_ratios': np.mean(sift_all_ratios, axis=0).tolist(),
            'harris_avg_counts': np.mean(harris_all_counts, axis=0).tolist(),
            'sift_avg_counts': np.mean(sift_all_counts, axis=0).tolist()
        }
    
    return results


def generate_evaluation_report(results: dict) -> str:
    """
    Generate a text report from evaluation results.
    """
    report = []
    report.append("=" * 60)
    report.append("TASK 3: Performance Evaluation Report")
    report.append("=" * 60)
    
    # Part A: Keypoint Count Comparison
    report.append("\n" + "-" * 60)
    report.append("PART A: Keypoint Count Comparison")
    report.append("-" * 60)
    
    report.append("\nBaseline keypoint counts (no transformation):\n")
    report.append(f"{'Image':<20} {'Harris':>10} {'SIFT':>10} {'Ratio':>10}")
    report.append("-" * 50)
    
    for img_name, img_results in results['per_image'].items():
        harris_count = img_results['scale']['harris']['counts'][
            img_results['scale']['levels'].index(1.0)
        ]
        sift_count = img_results['scale']['sift']['counts'][
            img_results['scale']['levels'].index(1.0)
        ]
        ratio = sift_count / harris_count if harris_count > 0 else 0
        report.append(f"{img_name:<20} {harris_count:>10} {sift_count:>10} {ratio:>10.2f}x")
    
    # Part B: Robustness Analysis
    report.append("\n" + "-" * 60)
    report.append("PART B: Robustness Analysis")
    report.append("-" * 60)
    
    transform_names = {
        'scale': 'Scale Changes',
        'rotation': 'Rotation',
        'blur': 'Gaussian Blur',
        'noise': 'Gaussian Noise',
        'illumination': 'Illumination Changes'
    }
    
    for transform_type, data in results['aggregated'].items():
        report.append(f"\n{transform_names.get(transform_type, transform_type)}:")
        report.append("-" * 40)
        
        levels = data['levels']
        harris_norm = data['harris_normalized']
        sift_norm = data['sift_normalized']
        
        report.append(f"{'Level':<15} {'Harris %':>12} {'SIFT %':>12}")
        for i, level in enumerate(levels):
            report.append(f"{str(level):<15} {harris_norm[i]:>12.1f} {sift_norm[i]:>12.1f}")
        
        harris_stability = min(harris_norm)
        sift_stability = min(sift_norm)
        report.append(f"\nMin retention:   Harris={harris_stability:.1f}%, SIFT={sift_stability:.1f}%")
        
        if sift_stability > harris_stability:
            report.append("Winner: SIFT (more stable)")
        elif harris_stability > sift_stability:
            report.append("Winner: Harris (more stable)")
        else:
            report.append("Result: Tie")
    
    return "\n".join(report)


def generate_distribution_report(distribution_results: dict) -> str:
    """
    Generate a text report for distribution analysis.
    """
    report = []
    report.append("\n" + "-" * 60)
    report.append("PART C: Keypoint Distribution Analysis")
    report.append("-" * 60)
    
    report.append("\nSpatial Distribution Statistics:\n")
    report.append(f"{'Image':<15} {'Detector':<10} {'Count':>8} {'Spread':>10} {'Coverage':>10}")
    report.append("-" * 55)
    
    for img_name, data in distribution_results.items():
        harris = data['harris']
        sift = data['sift']
        
        report.append(f"{img_name:<15} {'Harris':<10} {harris['count']:>8} {harris['spread']:>10.1f} {harris['coverage']:>9.1f}%")
        report.append(f"{'':<15} {'SIFT':<10} {sift['count']:>8} {sift['spread']:>10.1f} {sift['coverage']:>9.1f}%")
        report.append("")
    
    report.append("-" * 55)
    report.append("\nQuadrant Distribution (% of keypoints in each quadrant):")
    report.append("Quadrants: TL=Top-Left, TR=Top-Right, BL=Bottom-Left, BR=Bottom-Right\n")
    
    report.append(f"{'Image':<15} {'Detector':<10} {'TL':>8} {'TR':>8} {'BL':>8} {'BR':>8}")
    report.append("-" * 60)
    
    for img_name, data in distribution_results.items():
        harris_q = data['harris']['quadrant_distribution']
        sift_q = data['sift']['quadrant_distribution']
        
        report.append(f"{img_name:<15} {'Harris':<10} {harris_q[0]:>7.1f}% {harris_q[1]:>7.1f}% {harris_q[2]:>7.1f}% {harris_q[3]:>7.1f}%")
        report.append(f"{'':<15} {'SIFT':<10} {sift_q[0]:>7.1f}% {sift_q[1]:>7.1f}% {sift_q[2]:>7.1f}% {sift_q[3]:>7.1f}%")
        report.append("")
    
    report.append("-" * 55)
    report.append("\nOverall Comparison:")
    
    harris_avg_coverage = np.mean([d['harris']['coverage'] for d in distribution_results.values()])
    sift_avg_coverage = np.mean([d['sift']['coverage'] for d in distribution_results.values()])
    harris_avg_spread = np.mean([d['harris']['spread'] for d in distribution_results.values()])
    sift_avg_spread = np.mean([d['sift']['spread'] for d in distribution_results.values()])
    
    report.append(f"  Average Coverage: Harris={harris_avg_coverage:.1f}%, SIFT={sift_avg_coverage:.1f}%")
    report.append(f"  Average Spread: Harris={harris_avg_spread:.1f}, SIFT={sift_avg_spread:.1f}")
    
    if sift_avg_coverage > harris_avg_coverage:
        report.append("  Better Coverage: SIFT")
    else:
        report.append("  Better Coverage: Harris")
    
    if sift_avg_spread > harris_avg_spread:
        report.append("  More Spread: SIFT")
    else:
        report.append("  More Spread: Harris")
    
    return "\n".join(report)


def generate_matching_report(matching_results: dict) -> str:
    """
    Generate a text report for keypoint matching analysis.
    
    Args:
        matching_results: Results from run_matching_evaluation
    
    Returns:
        Formatted report string
    """
    report = []
    report.append("\n" + "-" * 60)
    report.append("PART D: Keypoint Matching Analysis")
    report.append("-" * 60)
    
    transform_names = {
        'scale': 'Scale Changes',
        'rotation': 'Rotation',
        'blur': 'Gaussian Blur',
        'noise': 'Gaussian Noise',
        'illumination': 'Illumination Changes'
    }
    
    report.append("\nMatching Rate (% of original keypoints matched):\n")
    
    for transform_type, data in matching_results['aggregated'].items():
        report.append(f"\n{transform_names.get(transform_type, transform_type)}:")
        report.append("-" * 45)
        
        levels = data['levels']
        harris_ratios = data['harris_avg_ratios']
        sift_ratios = data['sift_avg_ratios']
        
        report.append(f"{'Level':<15} {'Harris %':>12} {'SIFT %':>12}")
        for i, level in enumerate(levels):
            report.append(f"{str(level):<15} {harris_ratios[i]:>12.1f} {sift_ratios[i]:>12.1f}")
        
        # Determine winner (higher matching rate = better)
        harris_avg = np.mean(harris_ratios)
        sift_avg = np.mean(sift_ratios)
        
        report.append(f"\nAvg match rate: Harris={harris_avg:.1f}%, SIFT={sift_avg:.1f}%")
        
        if sift_avg > harris_avg:
            report.append("Winner: SIFT (better matching)")
        elif harris_avg > sift_avg:
            report.append("Winner: Harris (better matching)")
        else:
            report.append("Result: Tie")
    
    # Overall summary
    report.append("\n" + "-" * 45)
    report.append("Overall Matching Summary:")
    report.append("-" * 45)
    
    all_harris_ratios = []
    all_sift_ratios = []
    
    for transform_type, data in matching_results['aggregated'].items():
        all_harris_ratios.extend(data['harris_avg_ratios'])
        all_sift_ratios.extend(data['sift_avg_ratios'])
    
    overall_harris = np.mean(all_harris_ratios)
    overall_sift = np.mean(all_sift_ratios)
    
    report.append(f"  Overall avg match rate: Harris={overall_harris:.1f}%, SIFT={overall_sift:.1f}%")
    
    if overall_sift > overall_harris:
        report.append("  Overall Winner: SIFT")
    else:
        report.append("  Overall Winner: Harris")
    
    return "\n".join(report)