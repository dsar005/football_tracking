"""
Pitch mapping module: Homography estimation and coordinate transformations.
Handles pitch→world→grid mapping with fixed 16×16 grid.
"""

import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional
import config_enhanced as cfg


class PitchMapper:
    """Handles homography and coordinate transformations."""
    
    def __init__(self):
        self.H = None  # Current homography matrix
        self.H_inv = None  # Inverse homography
        self.H_history = []  # Recent valid H matrices for smoothing
        self.last_valid_H = None
        
    def estimate_homography(self, 
                          pixel_keypoints: np.ndarray,
                          world_keypoints: np.ndarray) -> Optional[np.ndarray]:
        """
        Estimate homography matrix from pixel to world coordinates.
        
        Args:
            pixel_keypoints: (N, 2) array of pixel coordinates
            world_keypoints: (N, 2) array of world coordinates (meters)
            
        Returns:
            H: 3×3 homography matrix or None if estimation fails
        """
        if len(pixel_keypoints) < cfg.HOMOGRAPHY_MIN_INLIERS:
            return None
            
        try:
            H, mask = cv2.findHomography(
                pixel_keypoints.astype(np.float32),
                world_keypoints.astype(np.float32),
                method=cv2.RANSAC,
                ransacReprojThreshold=cfg.HOMOGRAPHY_RANSAC_THRESHOLD,
                maxIters=cfg.HOMOGRAPHY_MAX_ITERATIONS
            )
            
            if H is None:
                return None
                
            # Validate homography
            num_inliers = np.sum(mask)
            if num_inliers < cfg.HOMOGRAPHY_MIN_INLIERS:
                return None
                
            # Check reprojection error
            reproj_error = self._compute_reprojection_error(
                H, pixel_keypoints, world_keypoints
            )
            
            if reproj_error > cfg.HOMOGRAPHY_MAX_REPROJ_ERROR:
                return None
                
            # Check determinant (non-degenerate)
            if abs(np.linalg.det(H)) < 1e-5:
                return None
                
            return H
            
        except Exception as e:
            print(f"⚠️ Homography estimation failed: {e}")
            return None
    
    def _compute_reprojection_error(self, H, src_points, dst_points):
        """Compute average reprojection error."""
        src_points_h = np.hstack([src_points, np.ones((len(src_points), 1))])
        projected = (H @ src_points_h.T).T
        projected = projected[:, :2] / projected[:, 2:]
        errors = np.linalg.norm(projected - dst_points, axis=1)
        return np.mean(errors)
    
    def update_homography(self, H: Optional[np.ndarray]) -> bool:
        """
        Update current homography with temporal smoothing.
        
        Args:
            H: New homography matrix
            
        Returns:
            True if homography is valid
        """
        if H is not None:
            # Add to history
            self.H_history.append(H)
            if len(self.H_history) > cfg.HOMOGRAPHY_TEMPORAL_SMOOTHING_WINDOW:
                self.H_history.pop(0)
            
            # Temporal smoothing
            if len(self.H_history) >= 2:
                self.H = np.mean(self.H_history, axis=0)
            else:
                self.H = H
            
            self.H_inv = np.linalg.inv(self.H)
            self.last_valid_H = self.H.copy()
            return True
        else:
            # Use last valid H if available
            if self.last_valid_H is not None:
                self.H = self.last_valid_H
                self.H_inv = np.linalg.inv(self.H)
                return True
            return False
    
    def pixel_to_world(self, pixel_coords: np.ndarray) -> np.ndarray:
        """
        Transform pixel coordinates to world coordinates (meters).
        
        Args:
            pixel_coords: (N, 2) array of [x, y] pixel positions
            
        Returns:
            world_coords: (N, 2) array of [x, y] world positions in meters
        """
        if self.H is None:
            return np.zeros_like(pixel_coords)
        
        # Reshape for cv2.perspectiveTransform
        pixel_coords_reshaped = pixel_coords.reshape(-1, 1, 2).astype(np.float32)
        world_coords = cv2.perspectiveTransform(pixel_coords_reshaped, self.H)
        world_coords = world_coords.reshape(-1, 2)
        
        # Clamp to pitch boundaries
        world_coords[:, 0] = np.clip(world_coords[:, 0], -cfg.PITCH_HALF_LENGTH, cfg.PITCH_HALF_LENGTH)
        world_coords[:, 1] = np.clip(world_coords[:, 1], -cfg.PITCH_HALF_WIDTH, cfg.PITCH_HALF_WIDTH)
        
        return world_coords
    
    def world_to_pixel(self, world_coords: np.ndarray) -> np.ndarray:
        """Transform world coordinates back to pixel coordinates."""
        if self.H_inv is None:
            return np.zeros_like(world_coords)
        
        world_coords_reshaped = world_coords.reshape(-1, 1, 2).astype(np.float32)
        pixel_coords = cv2.perspectiveTransform(world_coords_reshaped, self.H_inv)
        return pixel_coords.reshape(-1, 2)
    
    def world_to_grid(self, world_coords: np.ndarray) -> np.ndarray:
        """
        Transform world coordinates to fixed 16×16 grid indices.
        
        Args:
            world_coords: (N, 2) array of [x, y] world positions in meters
            
        Returns:
            grid_coords: (N, 2) array of [grid_x, grid_y] indices [0..15]
        """
        # Shift origin from center to top-left corner
        x_shifted = world_coords[:, 0] + cfg.PITCH_HALF_LENGTH  # [0, 105]
        y_shifted = world_coords[:, 1] + cfg.PITCH_HALF_WIDTH   # [0, 68]
        
        # Convert to grid indices
        grid_x = (x_shifted / cfg.CELL_WIDTH).astype(int)
        grid_y = (y_shifted / cfg.CELL_HEIGHT).astype(int)
        
        # Clamp to valid range
        grid_x = np.clip(grid_x, 0, cfg.GRID_COLS - 1)
        grid_y = np.clip(grid_y, 0, cfg.GRID_ROWS - 1)
        
        return np.stack([grid_x, grid_y], axis=1)
    
    def grid_to_world_center(self, grid_coords: np.ndarray) -> np.ndarray:
        """Get world coordinates of grid cell centers."""
        grid_x, grid_y = grid_coords[:, 0], grid_coords[:, 1]
        
        x_world = (grid_x + 0.5) * cfg.CELL_WIDTH - cfg.PITCH_HALF_LENGTH
        y_world = (grid_y + 0.5) * cfg.CELL_HEIGHT - cfg.PITCH_HALF_WIDTH
        
        return np.stack([x_world, y_world], axis=1)
    
    def is_on_pitch(self, world_coords: np.ndarray, tolerance: float = 2.0) -> np.ndarray:
        """
        Check if world coordinates are within pitch boundaries.
        
        Args:
            world_coords: (N, 2) array
            tolerance: Buffer zone in meters
            
        Returns:
            on_pitch: (N,) boolean array
        """
        x, y = world_coords[:, 0], world_coords[:, 1]
        
        x_valid = np.abs(x) <= (cfg.PITCH_HALF_LENGTH + tolerance)
        y_valid = np.abs(y) <= (cfg.PITCH_HALF_WIDTH + tolerance)
        
        return x_valid & y_valid


def detect_pitch_classical(image: np.ndarray) -> Optional[Dict]:
    """
    Classical CV pitch detection using green mask + Hough lines.
    Fallback when deep learning segmentation unavailable.
    
    Args:
        image: BGR image
        
    Returns:
        Dict with pitch_mask and keypoints or None
    """
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Green pitch mask
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    pitch_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    pitch_mask = cv2.morphologyEx(pitch_mask, cv2.MORPH_CLOSE, kernel)
    pitch_mask = cv2.morphologyEx(pitch_mask, cv2.MORPH_OPEN, kernel)
    
    # Find largest contour (pitch boundary)
    contours, _ = cv2.findContours(pitch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    pitch_contour = max(contours, key=cv2.contourArea)
    
    # Check if pitch area is reasonable (at least 30% of frame)
    pitch_area = cv2.contourArea(pitch_contour)
    frame_area = image.shape[0] * image.shape[1]
    
    if pitch_area < 0.3 * frame_area:
        return None
    
    # Approximate polygon to get corners
    epsilon = 0.02 * cv2.arcLength(pitch_contour, True)
    approx = cv2.approxPolyDP(pitch_contour, epsilon, True)
    
    # Extract corner points (ideally 4)
    if len(approx) >= 4:
        corners = approx[:4, 0, :]  # Take first 4 points
    else:
        # Get extreme points
        hull = cv2.convexHull(pitch_contour)
        corners = hull[::len(hull)//4, 0, :][:4]
    
    return {
        'pitch_mask': pitch_mask,
        'keypoints': {
            'pitch_corners': corners.tolist()
        },
        'confidence': pitch_area / frame_area,
        'method': 'classical'
    }


if __name__ == "__main__":
    print("✅ Pitch mapper module loaded")
    
    # Test coordinate transformations
    mapper = PitchMapper()
    
    # Create dummy homography (identity-like)
    H = np.array([
        [0.012, -0.0003, 960],
        [0.0005, 0.013, 540],
        [0.000011, -0.0000023, 1.0]
    ])
    
    mapper.update_homography(H)
    
    # Test transformations
    pixel_point = np.array([[960, 540]])  # Center of 1920×1080
    world_point = mapper.pixel_to_world(pixel_point)
    grid_point = mapper.world_to_grid(world_point)
    
    print(f"📍 Pixel {pixel_point[0]} → World {world_point[0]} → Grid {grid_point[0]}")
    print(f"✅ On pitch: {mapper.is_on_pitch(world_point)[0]}")
