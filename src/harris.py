"""
Harris Corner Detector - Implemented from scratch
"""

import numpy as np
from scipy.ndimage import convolve, maximum_filter


def compute_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute image gradients using Sobel operators.
    
    Args:
        image: Grayscale image (2D numpy array)
    
    Returns:
        Ix, Iy: Gradient images in x and y directions
    """
    # Sobel kernels
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)
    
    sobel_y = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float64)
    
    Ix = convolve(image.astype(np.float64), sobel_x)
    Iy = convolve(image.astype(np.float64), sobel_y)
    
    return Ix, Iy


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """
    Generate a 2D Gaussian kernel.
    
    Args:
        size: Kernel size (should be odd)
        sigma: Standard deviation of Gaussian
    
    Returns:
        2D Gaussian kernel normalized to sum to 1
    """
    ax = np.arange(-size // 2 + 1, size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def compute_second_moment_matrix(
    Ix: np.ndarray, 
    Iy: np.ndarray, 
    window_size: int = 5, 
    sigma: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the second-moment matrix (structure tensor) components.
    
    The second-moment matrix M at each pixel is:
    M = | Ix²   IxIy |
        | IxIy  Iy²  |
    
    We apply Gaussian weighting to aggregate local information.
    
    Args:
        Ix, Iy: Gradient images
        window_size: Size of Gaussian window
        sigma: Gaussian standard deviation
    
    Returns:
        Ixx, Iyy, Ixy: Smoothed gradient products
    """
    # Compute gradient products
    Ixx = Ix * Ix
    Iyy = Iy * Iy
    Ixy = Ix * Iy
    
    # Apply Gaussian smoothing
    gaussian = gaussian_kernel(window_size, sigma)
    
    Ixx = convolve(Ixx, gaussian)
    Iyy = convolve(Iyy, gaussian)
    Ixy = convolve(Ixy, gaussian)
    
    return Ixx, Iyy, Ixy


def compute_harris_response(
    Ixx: np.ndarray, 
    Iyy: np.ndarray, 
    Ixy: np.ndarray, 
    k: float = 0.04
) -> np.ndarray:
    """
    Compute Harris corner response R.
    
    R = det(M) - k * trace(M)²
    
    Where:
        det(M) = Ixx * Iyy - Ixy²
        trace(M) = Ixx + Iyy
    
    Args:
        Ixx, Iyy, Ixy: Second-moment matrix components
        k: Harris detector free parameter (typically 0.04-0.06)
    
    Returns:
        R: Harris response image
    """
    det_M = Ixx * Iyy - Ixy**2
    trace_M = Ixx + Iyy
    
    R = det_M - k * (trace_M ** 2)
    
    return R


def non_maximum_suppression(R: np.ndarray, window_size: int = 3) -> np.ndarray:
    """
    Apply non-maximum suppression to Harris response.
    
    Only keeps pixels that are local maxima within the window.
    
    Args:
        R: Harris response image
        window_size: Size of local neighborhood for suppression
    
    Returns:
        R with non-maxima suppressed (set to 0)
    """
    # Find local maxima
    local_max = maximum_filter(R, size=window_size)
    
    # Keep only pixels that are equal to local maximum
    R_suppressed = np.where(R == local_max, R, 0)
    
    return R_suppressed


def threshold_response(R: np.ndarray, threshold_ratio: float = 0.01) -> np.ndarray:
    """
    Apply thresholding to Harris response.
    
    Args:
        R: Harris response image (after NMS)
        threshold_ratio: Threshold as fraction of max response
    
    Returns:
        Binary mask of corner locations
    """
    threshold = threshold_ratio * R.max()
    corners = R > threshold
    return corners


def detect_harris_corners(
    image: np.ndarray,
    k: float = 0.04,
    window_size: int = 5,
    sigma: float = 1.0,
    nms_size: int = 3,
    threshold_ratio: float = 0.01
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Full Harris corner detection pipeline.
    
    Args:
        image: Input image (grayscale or BGR)
        k: Harris response parameter
        window_size: Gaussian window size for second-moment matrix
        sigma: Gaussian sigma
        nms_size: Non-maximum suppression window size
        threshold_ratio: Threshold as fraction of max response
    
    Returns:
        keypoints: Nx2 array of (x, y) corner coordinates
        response: Harris response image
        intermediates: Dictionary containing intermediate results for analysis
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = np.mean(image, axis=2)
    else:
        gray = image.copy()
    
    gray = gray.astype(np.float64)
    
    # Step 1: Compute gradients
    Ix, Iy = compute_gradients(gray)
    
    # Step 2: Compute second-moment matrix
    Ixx, Iyy, Ixy = compute_second_moment_matrix(Ix, Iy, window_size, sigma)
    
    # Step 3: Compute Harris response
    R = compute_harris_response(Ixx, Iyy, Ixy, k)
    
    # Step 4: Non-maximum suppression
    R_nms = non_maximum_suppression(R, nms_size)
    
    # Step 5: Thresholding
    corners_mask = threshold_response(R_nms, threshold_ratio)
    
    # Extract corner coordinates (y, x) -> (x, y) for consistency
    y_coords, x_coords = np.where(corners_mask)
    keypoints = np.column_stack([x_coords, y_coords])
    
    # Store intermediates for analysis
    intermediates = {
        'Ix': Ix,
        'Iy': Iy,
        'Ixx': Ixx,
        'Iyy': Iyy,
        'Ixy': Ixy,
        'response': R,
        'response_nms': R_nms,
        'corners_mask': corners_mask
    }
    
    return keypoints, R, intermediates


def study_parameter_effects(
    image: np.ndarray,
    k_values: list = [0.02, 0.04, 0.06, 0.08],
    threshold_values: list = [0.001, 0.01, 0.05, 0.1],
    window_sizes: list = [3, 5, 7, 9]
) -> dict:
    """
    Study the effects of different parameters on Harris detection.
    
    Args:
        image: Input image
        k_values: List of k parameter values to test
        threshold_values: List of threshold ratios to test
        window_sizes: List of window sizes to test
    
    Returns:
        Dictionary containing results for each parameter variation
    """
    results = {
        'k_variation': {},
        'threshold_variation': {},
        'window_variation': {}
    }
    
    # Test k parameter
    for k in k_values:
        kps, _, _ = detect_harris_corners(image, k=k)
        results['k_variation'][k] = {
            'keypoints': kps,
            'count': len(kps)
        }
    
    # Test threshold
    for thresh in threshold_values:
        kps, _, _ = detect_harris_corners(image, threshold_ratio=thresh)
        results['threshold_variation'][thresh] = {
            'keypoints': kps,
            'count': len(kps)
        }
    
    # Test window size
    for ws in window_sizes:
        kps, _, _ = detect_harris_corners(image, window_size=ws)
        results['window_variation'][ws] = {
            'keypoints': kps,
            'count': len(kps)
        }
    
    return results