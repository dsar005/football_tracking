"""
Grid mapping module for football field player localization.

This module handles:
- Dividing frames into a 16x16 grid
- Mapping player bounding box coordinates to grid cells
- Visualizing grids and player positions
- Converting between different coordinate systems
"""

import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class GridMapper:
    """
    Handles grid creation and coordinate mapping for football field analysis.
    
    The field is divided into a 16x16 grid where:
    - Each cell represents a specific area of the football field
    - Players are mapped to grid cells based on their bounding box centers
    """
    
    # Standard frame dimensions for processing
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    
    # Grid configuration
    GRID_COLS = 16
    GRID_ROWS = 16
    
    def __init__(self, frame_width: int = FRAME_WIDTH, frame_height: int = FRAME_HEIGHT):
        """
        Initialize the GridMapper.
        
        Args:
            frame_width: Width of the processed frames (default: 1280)
            frame_height: Height of the processed frames (default: 720)
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Calculate cell dimensions
        self.cell_width = frame_width / self.GRID_COLS
        self.cell_height = frame_height / self.GRID_ROWS
        
        print(f"🔧 GridMapper initialized:")
        print(f"   Frame size: {frame_width}x{frame_height}")
        print(f"   Grid: {self.GRID_COLS}x{self.GRID_ROWS}")
        print(f"   Cell size: {self.cell_width:.1f}x{self.cell_height:.1f} px")
    
    def resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize frame to standard dimensions.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            Resized frame
        """
        if frame.shape[:2] != (self.frame_height, self.frame_width):
            frame = cv2.resize(frame, (self.frame_width, self.frame_height))
        return frame
    
    def pixel_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert pixel coordinates to grid coordinates.
        
        Args:
            x: X coordinate in pixels
            y: Y coordinate in pixels
            
        Returns:
            Tuple of (grid_x, grid_y) coordinates
        """
        grid_x = int(x // self.cell_width)
        grid_y = int(y // self.cell_height)
        
        # Ensure coordinates are within bounds
        grid_x = max(0, min(grid_x, self.GRID_COLS - 1))
        grid_y = max(0, min(grid_y, self.GRID_ROWS - 1))
        
        return grid_x, grid_y
    
    def grid_to_pixel(self, grid_x: int, grid_y: int) -> Tuple[float, float]:
        """
        Convert grid coordinates to pixel coordinates (center of cell).
        
        Args:
            grid_x: Grid column index
            grid_y: Grid row index
            
        Returns:
            Tuple of (pixel_x, pixel_y) coordinates
        """
        pixel_x = (grid_x + 0.5) * self.cell_width
        pixel_y = (grid_y + 0.5) * self.cell_height
        
        return pixel_x, pixel_y
    
    def get_cell_bounds(self, grid_x: int, grid_y: int) -> Tuple[int, int, int, int]:
        """
        Get pixel bounds of a grid cell.
        
        Args:
            grid_x: Grid column index
            grid_y: Grid row index
            
        Returns:
            Tuple of (x1, y1, x2, y2) pixel coordinates
        """
        x1 = int(grid_x * self.cell_width)
        y1 = int(grid_y * self.cell_height)
        x2 = int((grid_x + 1) * self.cell_width)
        y2 = int((grid_y + 1) * self.cell_height)
        
        return x1, y1, x2, y2
    
    def map_detections_to_grid(self, detections: List[Dict]) -> List[Dict]:
        """
        Map YOLO detections to grid coordinates.
        
        Args:
            detections: List of detection dictionaries with bounding box info
            
        Returns:
            List of detections with added grid information
        """
        mapped_detections = []
        
        for detection in detections:
            # Get bounding box center
            x_center = detection.get('x_center', 0)
            y_center = detection.get('y_center', 0)
            
            # Map to grid
            grid_x, grid_y = self.pixel_to_grid(x_center, y_center)
            
            # Create enhanced detection dictionary
            mapped_detection = detection.copy()
            mapped_detection.update({
                'grid_x': grid_x,
                'grid_y': grid_y,
                'grid_position': (grid_x, grid_y),
                'cell_bounds': self.get_cell_bounds(grid_x, grid_y)
            })
            
            mapped_detections.append(mapped_detection)
        
        return mapped_detections
    
    def draw_grid_on_frame(self, 
                          frame: np.ndarray, 
                          color: Tuple[int, int, int] = (128, 128, 128),
                          thickness: int = 1) -> np.ndarray:
        """
        Draw grid lines on a frame.
        
        Args:
            frame: Input frame
            color: Grid line color in BGR format
            thickness: Line thickness
            
        Returns:
            Frame with grid overlay
        """
        frame_with_grid = frame.copy()
        
        # Draw vertical lines
        for i in range(1, self.GRID_COLS):
            x = int(i * self.cell_width)
            cv2.line(frame_with_grid, (x, 0), (x, self.frame_height), color, thickness)
        
        # Draw horizontal lines
        for i in range(1, self.GRID_ROWS):
            y = int(i * self.cell_height)
            cv2.line(frame_with_grid, (0, y), (self.frame_width, y), color, thickness)
        
        return frame_with_grid
    
    def draw_detections_on_frame(self, 
                                frame: np.ndarray,
                                detections: List[Dict],
                                draw_bboxes: bool = True,
                                draw_centers: bool = True,
                                draw_grid_highlights: bool = True) -> np.ndarray:
        """
        Draw player detections on a frame.
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            draw_bboxes: Whether to draw bounding boxes
            draw_centers: Whether to draw center points
            draw_grid_highlights: Whether to highlight grid cells with players
            
        Returns:
            Frame with detection overlays
        """
        result_frame = frame.copy()
        
        for i, detection in enumerate(detections):
            # Get coordinates
            x_center = int(detection.get('x_center', 0))
            y_center = int(detection.get('y_center', 0))
            width = detection.get('width', 0)
            height = detection.get('height', 0)
            confidence = detection.get('confidence', 0)
            
            # Calculate bounding box corners
            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)
            
            # Colors
            bbox_color = (0, 255, 0)  # Green for bounding box
            center_color = (0, 0, 255)  # Red for center point
            text_color = (255, 255, 255)  # White for text
            
            # Draw bounding box
            if draw_bboxes:
                cv2.rectangle(result_frame, (x1, y1), (x2, y2), bbox_color, 2)
            
            # Draw center point
            if draw_centers:
                cv2.circle(result_frame, (x_center, y_center), 5, center_color, -1)
            
            # Draw grid cell highlight
            if draw_grid_highlights and 'grid_x' in detection and 'grid_y' in detection:
                cell_x1, cell_y1, cell_x2, cell_y2 = self.get_cell_bounds(
                    detection['grid_x'], detection['grid_y']
                )
                # Draw semi-transparent highlight
                overlay = result_frame.copy()
                cv2.rectangle(overlay, (cell_x1, cell_y1), (cell_x2, cell_y2), (255, 255, 0), -1)
                result_frame = cv2.addWeighted(result_frame, 0.8, overlay, 0.2, 0)
            
            # Add text labels
            label = f"P{i+1}: ({detection.get('grid_x', '?')},{detection.get('grid_y', '?')}) {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            
            # Position text above bounding box
            text_x = max(0, x1)
            text_y = max(label_size[1] + 5, y1 - 5)
            
            # Draw text background
            cv2.rectangle(result_frame, 
                         (text_x, text_y - label_size[1] - 5),
                         (text_x + label_size[0], text_y + 5),
                         (0, 0, 0), -1)
            
            # Draw text
            cv2.putText(result_frame, label, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        
        return result_frame
    
    def create_grid_heatmap(self, detections_by_frame: Dict[int, List[Dict]]) -> np.ndarray:
        """
        Create a heatmap showing player density across grid cells.
        
        Args:
            detections_by_frame: Dictionary mapping frame numbers to detection lists
            
        Returns:
            2D numpy array representing the heatmap
        """
        heatmap = np.zeros((self.GRID_ROWS, self.GRID_COLS))
        
        for frame_num, detections in detections_by_frame.items():
            for detection in detections:
                if 'grid_x' in detection and 'grid_y' in detection:
                    grid_x = detection['grid_x']
                    grid_y = detection['grid_y']
                    heatmap[grid_y, grid_x] += 1
        
        return heatmap
    
    def visualize_heatmap(self, heatmap: np.ndarray, save_path: Optional[str] = None):
        """
        Visualize the grid heatmap using matplotlib.
        
        Args:
            heatmap: 2D array representing player density
            save_path: Optional path to save the visualization
        """
        plt.figure(figsize=(12, 8))
        plt.imshow(heatmap, cmap='hot', interpolation='nearest', origin='upper')
        plt.colorbar(label='Player Count')
        plt.title('Player Density Heatmap (16x16 Grid)')
        plt.xlabel('Grid X (Left to Right)')
        plt.ylabel('Grid Y (Top to Bottom)')
        
        # Add grid lines
        for i in range(self.GRID_COLS + 1):
            plt.axvline(x=i-0.5, color='white', linewidth=0.5, alpha=0.7)
        for i in range(self.GRID_ROWS + 1):
            plt.axhline(y=i-0.5, color='white', linewidth=0.5, alpha=0.7)
        
        # Add grid cell labels
        for i in range(self.GRID_ROWS):
            for j in range(self.GRID_COLS):
                if heatmap[i, j] > 0:
                    plt.text(j, i, f'{int(heatmap[i, j])}', 
                            ha='center', va='center', color='white', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Heatmap saved to {save_path}")
        
        plt.show()
    
    def get_grid_statistics(self, detections: List[Dict]) -> Dict:
        """
        Calculate statistics about player distribution across the grid.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Dictionary containing grid statistics
        """
        if not detections:
            return {'total_players': 0, 'occupied_cells': 0, 'avg_players_per_cell': 0}
        
        # Count players per cell
        cell_counts = {}
        for detection in detections:
            if 'grid_x' in detection and 'grid_y' in detection:
                cell = (detection['grid_x'], detection['grid_y'])
                cell_counts[cell] = cell_counts.get(cell, 0) + 1
        
        total_players = len(detections)
        occupied_cells = len(cell_counts)
        avg_players_per_cell = total_players / max(occupied_cells, 1)
        
        # Find most crowded cell
        most_crowded_cell = None
        max_players = 0
        if cell_counts:
            most_crowded_cell = max(cell_counts, key=cell_counts.get)
            max_players = cell_counts[most_crowded_cell]
        
        return {
            'total_players': total_players,
            'occupied_cells': occupied_cells,
            'total_cells': self.GRID_ROWS * self.GRID_COLS,
            'occupancy_rate': occupied_cells / (self.GRID_ROWS * self.GRID_COLS),
            'avg_players_per_cell': avg_players_per_cell,
            'most_crowded_cell': most_crowded_cell,
            'max_players_in_cell': max_players,
            'cell_distribution': cell_counts
        }


if __name__ == "__main__":
    # Example usage and testing
    print("🧪 Testing GridMapper functionality...")
    
    # Initialize mapper
    mapper = GridMapper()
    
    # Test coordinate conversion
    print("\n📍 Testing coordinate conversion:")
    test_points = [(640, 360), (0, 0), (1279, 719), (320, 180)]
    
    for x, y in test_points:
        grid_x, grid_y = mapper.pixel_to_grid(x, y)
        back_x, back_y = mapper.grid_to_pixel(grid_x, grid_y)
        print(f"   Pixel ({x}, {y}) -> Grid ({grid_x}, {grid_y}) -> Pixel ({back_x:.1f}, {back_y:.1f})")
    
    # Test detection mapping
    print("\n🎯 Testing detection mapping:")
    sample_detections = [
        {'x_center': 640, 'y_center': 360, 'width': 80, 'height': 120, 'confidence': 0.85},
        {'x_center': 200, 'y_center': 100, 'width': 60, 'height': 100, 'confidence': 0.78},
        {'x_center': 1000, 'y_center': 600, 'width': 70, 'height': 110, 'confidence': 0.92}
    ]
    
    mapped_detections = mapper.map_detections_to_grid(sample_detections)
    for i, detection in enumerate(mapped_detections):
        print(f"   Player {i+1}: Grid ({detection['grid_x']}, {detection['grid_y']}) - Conf: {detection['confidence']:.2f}")
    
    # Test statistics
    print("\n📊 Grid statistics:")
    stats = mapper.get_grid_statistics(mapped_detections)
    for key, value in stats.items():
        if key != 'cell_distribution':
            print(f"   {key}: {value}")
    
    print("\n✅ GridMapper testing completed!")