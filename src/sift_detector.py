"""
SIFT Keypoint Detector - OpenCV Wrapper
"""

import cv2
import numpy as np


def detect_sift_keypoints(
    image: np.ndarray,
    n_features: int = 0,
    n_octave_layers: int = 3,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10,
    sigma: float = 1.6
) -> tuple[np.ndarray, list, np.ndarray]:
    """
    Detect SIFT keypoints using OpenCV.
    
    Args:
        image: Input image (grayscale or BGR)
        n_features: Number of best features to retain (0 = no limit)
        n_octave_layers: Number of layers in each octave
        contrast_threshold: Filter out weak features
        edge_threshold: Filter out edge-like features
        sigma: Sigma for Gaussian applied to input image at octave 0
    
    Returns:
        keypoints_array: Nx2 array of (x, y) coordinates
        keypoints_raw: List of cv2.KeyPoint objects (contains scale, orientation)
        descriptors: NxM array of descriptors (M=128 for SIFT)
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Create SIFT detector
    sift = cv2.SIFT_create(
        nfeatures=n_features,
        nOctaveLayers=n_octave_layers,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
        sigma=sigma
    )
    
    # Detect keypoints and compute descriptors
    keypoints_raw, descriptors = sift.detectAndCompute(gray, None)
    
    # Extract (x, y) coordinates into array
    if len(keypoints_raw) > 0:
        keypoints_array = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints_raw])
    else:
        keypoints_array = np.array([]).reshape(0, 2)
    
    return keypoints_array, keypoints_raw, descriptors


def extract_keypoint_properties(keypoints_raw: list) -> dict:
    """
    Extract detailed properties from SIFT keypoints.
    
    Args:
        keypoints_raw: List of cv2.KeyPoint objects
    
    Returns:
        Dictionary with arrays of properties:
        - locations: Nx2 array of (x, y)
        - scales: N array of keypoint sizes
        - orientations: N array of angles (degrees)
        - responses: N array of keypoint responses
        - octaves: N array of octave indices
    """
    if len(keypoints_raw) == 0:
        return {
            'locations': np.array([]).reshape(0, 2),
            'scales': np.array([]),
            'orientations': np.array([]),
            'responses': np.array([]),
            'octaves': np.array([])
        }
    
    locations = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints_raw])
    scales = np.array([kp.size for kp in keypoints_raw])
    orientations = np.array([kp.angle for kp in keypoints_raw])
    responses = np.array([kp.response for kp in keypoints_raw])
    octaves = np.array([kp.octave for kp in keypoints_raw])
    
    return {
        'locations': locations,
        'scales': scales,
        'orientations': orientations,
        'responses': responses,
        'octaves': octaves
    }


def get_sift_summary(keypoints_raw: list) -> dict:
    """
    Get summary statistics of SIFT keypoints.
    
    Args:
        keypoints_raw: List of cv2.KeyPoint objects
    
    Returns:
        Dictionary with summary statistics
    """
    if len(keypoints_raw) == 0:
        return {
            'count': 0,
            'scale_min': 0,
            'scale_max': 0,
            'scale_mean': 0,
            'orientation_distribution': {}
        }
    
    props = extract_keypoint_properties(keypoints_raw)
    
    # Orientation histogram (8 bins)
    orientation_bins = np.histogram(props['orientations'], bins=8, range=(0, 360))[0]
    orientation_labels = ['0-45', '45-90', '90-135', '135-180', 
                          '180-225', '225-270', '270-315', '315-360']
    orientation_dist = dict(zip(orientation_labels, orientation_bins.tolist()))
    
    return {
        'count': len(keypoints_raw),
        'scale_min': float(props['scales'].min()),
        'scale_max': float(props['scales'].max()),
        'scale_mean': float(props['scales'].mean()),
        'orientation_distribution': orientation_dist
    }