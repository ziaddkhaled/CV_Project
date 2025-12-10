"""
Image Transformations for Robustness Evaluation
"""

import cv2
import numpy as np


def apply_scale(image: np.ndarray, scale_factor: float) -> np.ndarray:
    """
    Apply scale transformation to image.
    
    Args:
        image: Input image
        scale_factor: Scale factor (e.g., 0.5 = half size, 2.0 = double size)
    
    Returns:
        Scaled image
    """
    if scale_factor == 1.0:
        return image.copy()
    
    height, width = image.shape[:2]
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)
    
    # Use appropriate interpolation
    if scale_factor < 1.0:
        interpolation = cv2.INTER_AREA  # Better for shrinking
    else:
        interpolation = cv2.INTER_LINEAR  # Better for enlarging
    
    scaled = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    return scaled


def apply_rotation(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Apply rotation transformation to image.
    
    Args:
        image: Input image
        angle: Rotation angle in degrees (counter-clockwise)
    
    Returns:
        Rotated image
    """
    if angle == 0:
        return image.copy()
    
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    
    # Get rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Calculate new image bounds
    cos = np.abs(rotation_matrix[0, 0])
    sin = np.abs(rotation_matrix[0, 1])
    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)
    
    # Adjust rotation matrix for translation
    rotation_matrix[0, 2] += (new_width - width) / 2
    rotation_matrix[1, 2] += (new_height - height) / 2
    
    # Apply rotation
    rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height))
    return rotated


def apply_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Apply Gaussian blur to image.
    
    Args:
        image: Input image
        sigma: Standard deviation of Gaussian kernel (0 = no blur)
    
    Returns:
        Blurred image
    """
    if sigma == 0:
        return image.copy()
    
    # Kernel size should be odd and proportional to sigma
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    return blurred


def apply_noise(image: np.ndarray, noise_level: float) -> np.ndarray:
    """
    Apply Gaussian noise to image.
    
    Args:
        image: Input image
        noise_level: Noise level as fraction of 255 (e.g., 0.1 = 10% noise)
    
    Returns:
        Noisy image
    """
    if noise_level == 0:
        return image.copy()
    
    # Generate Gaussian noise
    noise = np.random.normal(0, noise_level * 255, image.shape)
    
    # Add noise and clip to valid range
    noisy = image.astype(np.float64) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    
    return noisy


def apply_illumination(image: np.ndarray, factor: float) -> np.ndarray:
    """
    Apply illumination (brightness) change to image.
    
    Args:
        image: Input image
        factor: Brightness factor (e.g., 0.5 = darker, 1.5 = brighter)
    
    Returns:
        Brightness-adjusted image
    """
    if factor == 1.0:
        return image.copy()
    
    # Convert to float, apply factor, clip and convert back
    adjusted = image.astype(np.float64) * factor
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    
    return adjusted


def get_transformation_levels() -> dict:
    """
    Get default transformation levels for robustness evaluation.
    
    Returns:
        Dictionary with transformation types and their levels
    """
    return {
        'scale': [0.5, 0.75, 1.0, 1.5, 2.0],
        'rotation': [0, 30, 60, 90, 120, 150],
        'blur': [0, 1, 2, 3, 4],
        'noise': [0.0, 0.05, 0.10, 0.15, 0.20],
        'illumination': [0.5, 0.75, 1.0, 1.25, 1.5]
    }


def apply_transformation(
    image: np.ndarray, 
    transform_type: str, 
    level: float
) -> np.ndarray:
    """
    Apply a specified transformation at a given level.
    
    Args:
        image: Input image
        transform_type: One of 'scale', 'rotation', 'blur', 'noise', 'illumination'
        level: Transformation level/parameter
    
    Returns:
        Transformed image
    """
    transform_functions = {
        'scale': apply_scale,
        'rotation': apply_rotation,
        'blur': apply_blur,
        'noise': apply_noise,
        'illumination': apply_illumination
    }
    
    if transform_type not in transform_functions:
        raise ValueError(f"Unknown transformation: {transform_type}")
    
    return transform_functions[transform_type](image, level)


def generate_transformation_samples(
    image: np.ndarray,
    transform_type: str,
    levels: list = None
) -> list:
    """
    Generate a series of transformed images for visualization.
    
    Args:
        image: Input image
        transform_type: Type of transformation
        levels: List of transformation levels (uses defaults if None)
    
    Returns:
        List of (level, transformed_image) tuples
    """
    if levels is None:
        levels = get_transformation_levels()[transform_type]
    
    samples = []
    for level in levels:
        transformed = apply_transformation(image, transform_type, level)
        samples.append((level, transformed))
    
    return samples