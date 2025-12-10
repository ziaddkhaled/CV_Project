"""
Computer Vision Project: Harris vs SIFT Comparison
Task 1: Harris Corner Detector
Task 2: SIFT Keypoint Detector
Task 3: Performance Evaluation
"""

import cv2
import os
import glob

from src.harris import detect_harris_corners, study_parameter_effects
from src.sift_detector import detect_sift_keypoints, extract_keypoint_properties, get_sift_summary
from src.transformations import (
    get_transformation_levels,
    apply_transformation,
    generate_transformation_samples
)
from src.evaluation import (
    run_full_evaluation,
    generate_evaluation_report,
    compare_distributions,
    generate_distribution_report,
    run_matching_evaluation,
    generate_matching_report,
    compute_harris_descriptors,
    match_keypoints
)
from src.visualization import (
    visualize_keypoints,
    visualize_harris_intermediates,
    visualize_parameter_study,
    visualize_sift_keypoints,
    visualize_sift_properties,
    compare_detectors_visual,
    visualize_robustness_curve,
    visualize_keypoint_comparison_bar,
    visualize_transformation_samples,
    visualize_all_robustness_curves,
    visualize_keypoint_distribution,
    visualize_keypoint_heatmap,
    visualize_quadrant_distribution,
    visualize_coverage_comparison,
    visualize_keypoint_matches,
    visualize_matching_robustness_curve,
    visualize_all_matching_curves
)


def load_images(data_dir: str = 'data') -> dict:
    """Load all images from the data directory."""
    images = {}
    image_paths = glob.glob(os.path.join(data_dir, '*.jpg'))
    
    for path in image_paths:
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        if img is not None:
            images[name] = img
            print(f"Loaded: {name} - Shape: {img.shape}")
        else:
            print(f"Failed to load: {path}")
    
    return images


def task1_harris_detection(images: dict, results_dir: str = 'results/task1'):
    """
    Task 1: Harris Corner Detector
    """
    os.makedirs(results_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("TASK 1: Harris Corner Detector")
    print("="*60)
    
    keypoint_counts = {}
    
    for name, image in images.items():
        print(f"\nProcessing: {name}")
        print("-" * 40)
        
        keypoints, response, intermediates = detect_harris_corners(
            image,
            k=0.04,
            window_size=5,
            sigma=1.0,
            nms_size=3,
            threshold_ratio=0.01
        )
        
        keypoint_counts[name] = len(keypoints)
        print(f"Detected {len(keypoints)} corners")
        
        visualize_keypoints(
            image,
            keypoints,
            title=f"Harris Corners - {name}",
            save_path=os.path.join(results_dir, f'{name}_harris_keypoints.png'),
            show=False
        )
        
        if name == list(images.keys())[0]:
            visualize_harris_intermediates(
                intermediates,
                save_path=os.path.join(results_dir, f'{name}_harris_intermediates.png'),
                show=False
            )
    
    first_image_name = list(images.keys())[0]
    first_image = images[first_image_name]
    
    print(f"\nParameter study on: {first_image_name}")
    print("-" * 40)
    
    param_results = study_parameter_effects(first_image)
    
    visualize_parameter_study(
        param_results,
        save_path=os.path.join(results_dir, 'harris_parameter_study.png'),
        show=False
    )
    
    print("\n--- Parameter Study Results ---")
    
    print("\nK parameter effect:")
    for k, data in param_results['k_variation'].items():
        print(f"  k={k}: {data['count']} keypoints")
    
    print("\nThreshold effect:")
    for t, data in param_results['threshold_variation'].items():
        print(f"  threshold={t}: {data['count']} keypoints")
    
    print("\nWindow size effect:")
    for ws, data in param_results['window_variation'].items():
        print(f"  window_size={ws}: {data['count']} keypoints")
    
    with open(os.path.join(results_dir, 'task1_results.txt'), 'w') as f:
        f.write("TASK 1: Harris Corner Detection Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Default Parameters Used:\n")
        f.write("  k = 0.04\n")
        f.write("  window_size = 5\n")
        f.write("  sigma = 1.0\n")
        f.write("  nms_size = 3\n")
        f.write("  threshold_ratio = 0.01\n\n")
        
        f.write("-" * 50 + "\n")
        f.write("Keypoint Counts per Image:\n")
        f.write("-" * 50 + "\n")
        for name, count in keypoint_counts.items():
            f.write(f"  {name}: {count} keypoints\n")
        
        f.write("\n" + "-" * 50 + "\n")
        f.write(f"Parameter Study (on {first_image_name}):\n")
        f.write("-" * 50 + "\n\n")
        
        f.write("K parameter effect:\n")
        for k, data in param_results['k_variation'].items():
            f.write(f"  k={k}: {data['count']} keypoints\n")
        
        f.write("\nThreshold effect:\n")
        for t, data in param_results['threshold_variation'].items():
            f.write(f"  threshold={t}: {data['count']} keypoints\n")
        
        f.write("\nWindow size effect:\n")
        for ws, data in param_results['window_variation'].items():
            f.write(f"  window_size={ws}: {data['count']} keypoints\n")
    
    print(f"\nResults saved to '{results_dir}/'")


def task2_sift_detection(images: dict, results_dir: str = 'results/task2'):
    """
    Task 2: SIFT Keypoint Detector
    """
    os.makedirs(results_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("TASK 2: SIFT Keypoint Detector")
    print("="*60)
    
    all_summaries = {}
    
    for name, image in images.items():
        print(f"\nProcessing: {name}")
        print("-" * 40)
        
        keypoints_array, keypoints_raw, descriptors = detect_sift_keypoints(image)
        
        summary = get_sift_summary(keypoints_raw)
        all_summaries[name] = summary
        
        print(f"Detected {summary['count']} keypoints")
        print(f"Scale range: {summary['scale_min']:.2f} - {summary['scale_max']:.2f}")
        print(f"Mean scale: {summary['scale_mean']:.2f}")
        
        visualize_sift_keypoints(
            image,
            keypoints_raw,
            title=f"SIFT Keypoints - {name}",
            save_path=os.path.join(results_dir, f'{name}_sift_keypoints.png'),
            show=False
        )
        
        if name == list(images.keys())[0]:
            visualize_sift_properties(
                keypoints_raw,
                title=f"SIFT Properties - {name}",
                save_path=os.path.join(results_dir, f'{name}_sift_properties.png'),
                show=False
            )
    
    with open(os.path.join(results_dir, 'task2_results.txt'), 'w') as f:
        f.write("TASK 2: SIFT Keypoint Detection Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Default Parameters Used:\n")
        f.write("  n_features = 0 (no limit)\n")
        f.write("  n_octave_layers = 3\n")
        f.write("  contrast_threshold = 0.04\n")
        f.write("  edge_threshold = 10\n")
        f.write("  sigma = 1.6\n\n")
        
        f.write("-" * 50 + "\n")
        f.write("Results per Image:\n")
        f.write("-" * 50 + "\n\n")
        
        for name, summary in all_summaries.items():
            f.write(f"{name}:\n")
            f.write(f"  Keypoint count: {summary['count']}\n")
            f.write(f"  Scale min: {summary['scale_min']:.2f}\n")
            f.write(f"  Scale max: {summary['scale_max']:.2f}\n")
            f.write(f"  Scale mean: {summary['scale_mean']:.2f}\n")
            f.write(f"  Orientation distribution:\n")
            for bin_name, count in summary['orientation_distribution'].items():
                f.write(f"    {bin_name}°: {count}\n")
            f.write("\n")
    
    print(f"\nResults saved to '{results_dir}/'")


def task3_performance_evaluation(images: dict, results_dir: str = 'results/task3'):
    """
    Task 3: Performance Evaluation
    - Part A: Keypoint Count Comparison
    - Part B: Robustness Analysis
    - Part C: Keypoint Distribution Analysis
    - Part D: Keypoint Matching Analysis
    """
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'transformation_samples'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'robustness_curves'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'distribution_analysis'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'matching_analysis'), exist_ok=True)
    
    print("\n" + "="*60)
    print("TASK 3: Performance Evaluation")
    print("="*60)
    
    # ===== PART A: Keypoint Count Comparison =====
    print("\n" + "-"*60)
    print("PART A: Keypoint Count Comparison")
    print("-"*60)
    
    image_names = []
    harris_counts = []
    sift_counts = []
    harris_keypoints_dict = {}
    sift_keypoints_dict = {}
    sift_keypoints_raw_dict = {}
    
    for name, image in images.items():
        harris_kps, _, _ = detect_harris_corners(image)
        sift_kps, sift_kps_raw, _ = detect_sift_keypoints(image)
        
        image_names.append(name)
        harris_counts.append(len(harris_kps))
        sift_counts.append(len(sift_kps))
        harris_keypoints_dict[name] = harris_kps
        sift_keypoints_dict[name] = sift_kps
        sift_keypoints_raw_dict[name] = sift_kps_raw
        
        print(f"{name}: Harris={len(harris_kps)}, SIFT={len(sift_kps)}")
        
        compare_detectors_visual(
            image,
            harris_kps,
            sift_kps,
            title=f"Harris vs SIFT - {name}",
            save_path=os.path.join(results_dir, f'{name}_comparison.png'),
            show=False
        )
    
    visualize_keypoint_comparison_bar(
        image_names,
        harris_counts,
        sift_counts,
        title="Keypoint Count Comparison: Harris vs SIFT",
        save_path=os.path.join(results_dir, 'keypoint_comparison.png'),
        show=False
    )
    
    # ===== PART B: Robustness Analysis =====
    print("\n" + "-"*60)
    print("PART B: Robustness Analysis")
    print("-"*60)
    
    transformation_levels = get_transformation_levels()
    
    first_image_name = list(images.keys())[0]
    first_image = images[first_image_name]
    
    print("\nGenerating transformation samples...")
    for transform_type in transformation_levels.keys():
        samples = generate_transformation_samples(
            first_image, 
            transform_type,
            transformation_levels[transform_type]
        )
        visualize_transformation_samples(
            first_image,
            samples,
            transform_type,
            save_path=os.path.join(results_dir, 'transformation_samples', f'{transform_type}_samples.png'),
            show=False
        )
    
    print("\nRunning robustness evaluation...")
    print("This may take a moment...")
    
    evaluation_results = run_full_evaluation(
        images,
        detect_harris_corners,
        detect_sift_keypoints,
        apply_transformation,
        transformation_levels
    )
    
    print("\nGenerating robustness curves...")
    for transform_type, data in evaluation_results['aggregated'].items():
        print(f"  - {transform_type}")
        visualize_robustness_curve(
            data['levels'],
            data['harris_normalized'],
            data['sift_normalized'],
            transform_type,
            ylabel="Keypoints (% of baseline)",
            save_path=os.path.join(results_dir, 'robustness_curves', f'robustness_{transform_type}.png'),
            show=False
        )
    
    visualize_all_robustness_curves(
        evaluation_results['aggregated'],
        save_path=os.path.join(results_dir, 'all_robustness_curves.png'),
        show=False
    )
    
    # ===== PART C: Keypoint Distribution Analysis =====
    print("\n" + "-"*60)
    print("PART C: Keypoint Distribution Analysis")
    print("-"*60)
    
    distribution_results = {}
    
    for name, image in images.items():
        print(f"\nAnalyzing distribution: {name}")
        
        harris_kps = harris_keypoints_dict[name]
        sift_kps = sift_keypoints_dict[name]
        
        dist_comparison = compare_distributions(harris_kps, sift_kps, image.shape)
        distribution_results[name] = dist_comparison
        
        print(f"  Harris - Coverage: {dist_comparison['harris']['coverage']:.1f}%, Spread: {dist_comparison['harris']['spread']:.1f}")
        print(f"  SIFT   - Coverage: {dist_comparison['sift']['coverage']:.1f}%, Spread: {dist_comparison['sift']['spread']:.1f}")
        
        visualize_keypoint_distribution(
            image,
            harris_kps,
            sift_kps,
            title=f"Keypoint Distribution - {name}",
            save_path=os.path.join(results_dir, 'distribution_analysis', f'{name}_scatter.png'),
            show=False
        )
        
        visualize_keypoint_heatmap(
            image,
            harris_kps,
            sift_kps,
            title=f"Keypoint Density - {name}",
            save_path=os.path.join(results_dir, 'distribution_analysis', f'{name}_heatmap.png'),
            show=False
        )
    
    visualize_quadrant_distribution(
        distribution_results,
        save_path=os.path.join(results_dir, 'distribution_analysis', 'quadrant_distribution.png'),
        show=False
    )
    
    visualize_coverage_comparison(
        distribution_results,
        save_path=os.path.join(results_dir, 'distribution_analysis', 'coverage_comparison.png'),
        show=False
    )
    
    # ===== PART D: Keypoint Matching Analysis =====
    print("\n" + "-"*60)
    print("PART D: Keypoint Matching Analysis")
    print("-"*60)
    
    print("\nRunning matching evaluation...")
    print("This may take a few minutes...")
    
    matching_results = run_matching_evaluation(
        images,
        detect_harris_corners,
        detect_sift_keypoints,
        apply_transformation,
        transformation_levels
    )
    
    # Generate matching visualizations for first image with rotation
    print("\nGenerating match visualizations...")
    first_img = images[first_image_name]
    rotated_img = apply_transformation(first_img, 'rotation', 30)
    
    # Harris matching visualization
    harris_kps_orig, _, _ = detect_harris_corners(first_img)
    harris_kps_trans, _, _ = detect_harris_corners(rotated_img)
    harris_cv_orig, harris_desc_orig = compute_harris_descriptors(first_img, harris_kps_orig)
    harris_cv_trans, harris_desc_trans = compute_harris_descriptors(rotated_img, harris_kps_trans)
    harris_matches = match_keypoints(harris_desc_orig, harris_desc_trans)
    
    visualize_keypoint_matches(
        first_img, rotated_img,
        harris_cv_orig, harris_cv_trans,
        harris_matches,
        title=f"Harris Matches (30° rotation) - {first_image_name}",
        save_path=os.path.join(results_dir, 'matching_analysis', f'{first_image_name}_harris_matches.png'),
        show=False
    )
    
    # SIFT matching visualization
    sift_kps_orig, sift_cv_orig, sift_desc_orig = detect_sift_keypoints(first_img)
    sift_kps_trans, sift_cv_trans, sift_desc_trans = detect_sift_keypoints(rotated_img)
    sift_matches = match_keypoints(sift_desc_orig, sift_desc_trans)
    
    visualize_keypoint_matches(
        first_img, rotated_img,
        sift_cv_orig, sift_cv_trans,
        sift_matches,
        title=f"SIFT Matches (30° rotation) - {first_image_name}",
        save_path=os.path.join(results_dir, 'matching_analysis', f'{first_image_name}_sift_matches.png'),
        show=False
    )
    
    # Generate matching robustness curves
    print("\nGenerating matching robustness curves...")
    for transform_type, data in matching_results['aggregated'].items():
        print(f"  - {transform_type}")
        visualize_matching_robustness_curve(
            data['levels'],
            data['harris_avg_ratios'],
            data['sift_avg_ratios'],
            transform_type,
            save_path=os.path.join(results_dir, 'matching_analysis', f'matching_{transform_type}.png'),
            show=False
        )
    
    visualize_all_matching_curves(
        matching_results['aggregated'],
        save_path=os.path.join(results_dir, 'all_matching_curves.png'),
        show=False
    )
    
    # Print matching summary
    print("\nMatching Results Summary:")
    for transform_type, data in matching_results['aggregated'].items():
        harris_avg = sum(data['harris_avg_ratios']) / len(data['harris_avg_ratios'])
        sift_avg = sum(data['sift_avg_ratios']) / len(data['sift_avg_ratios'])
        print(f"  {transform_type}: Harris={harris_avg:.1f}%, SIFT={sift_avg:.1f}%")
    
    # Generate reports
    robustness_report = generate_evaluation_report(evaluation_results)
    distribution_report = generate_distribution_report(distribution_results)
    matching_report = generate_matching_report(matching_results)
    
    full_report = robustness_report + "\n" + distribution_report + "\n" + matching_report
    
    print("\n" + full_report)
    
    with open(os.path.join(results_dir, 'task3_results.txt'), 'w') as f:
        f.write(full_report)
        
        f.write("\n\n" + "="*60 + "\n")
        f.write("RAW DATA\n")
        f.write("="*60 + "\n")
        
        f.write("\n--- Robustness Data ---\n")
        for transform_type, data in evaluation_results['aggregated'].items():
            f.write(f"\n{transform_type.upper()}:\n")
            f.write(f"Levels: {data['levels']}\n")
            f.write(f"Harris avg counts: {[f'{c:.1f}' for c in data['harris_avg_counts']]}\n")
            f.write(f"SIFT avg counts: {[f'{c:.1f}' for c in data['sift_avg_counts']]}\n")
            f.write(f"Harris normalized: {[f'{c:.1f}%' for c in data['harris_normalized']]}\n")
            f.write(f"SIFT normalized: {[f'{c:.1f}%' for c in data['sift_normalized']]}\n")
        
        f.write("\n--- Distribution Data ---\n")
        for img_name, data in distribution_results.items():
            f.write(f"\n{img_name}:\n")
            f.write(f"  Harris: count={data['harris']['count']}, coverage={data['harris']['coverage']:.1f}%, spread={data['harris']['spread']:.1f}\n")
            f.write(f"  SIFT: count={data['sift']['count']}, coverage={data['sift']['coverage']:.1f}%, spread={data['sift']['spread']:.1f}\n")
            f.write(f"  Harris quadrants: {[f'{q:.1f}%' for q in data['harris']['quadrant_distribution']]}\n")
            f.write(f"  SIFT quadrants: {[f'{q:.1f}%' for q in data['sift']['quadrant_distribution']]}\n")
        
        f.write("\n--- Matching Data ---\n")
        for transform_type, data in matching_results['aggregated'].items():
            f.write(f"\n{transform_type.upper()}:\n")
            f.write(f"Levels: {data['levels']}\n")
            f.write(f"Harris avg match rates: {[f'{r:.1f}%' for r in data['harris_avg_ratios']]}\n")
            f.write(f"SIFT avg match rates: {[f'{r:.1f}%' for r in data['sift_avg_ratios']]}\n")
    
    print(f"\nResults saved to '{results_dir}/'")


def main():
    print("Loading images...")
    images = load_images('data')
    
    if not images:
        print("No images found in 'data/' directory!")
        print("Please add .jpg images to the data folder.")
        return
    
    print(f"\nLoaded {len(images)} images")
    
    task1_harris_detection(images)
    task2_sift_detection(images)
    task3_performance_evaluation(images)
    
    print("\n" + "="*60)
    print("ALL TASKS COMPLETE!")
    print("="*60)
    print("\nResults saved in:")
    print("  - results/task1/  (Harris implementation)")
    print("  - results/task2/  (SIFT implementation)")
    print("  - results/task3/  (Performance evaluation)")
    print("    - Part A: Keypoint count comparison")
    print("    - Part B: Robustness analysis")
    print("    - Part C: Distribution analysis")
    print("    - Part D: Matching analysis")


if __name__ == "__main__":
    main()