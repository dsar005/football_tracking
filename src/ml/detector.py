"""
YOLOv8 detection module for football player detection.

This module handles:
- Loading and initializing YOLOv8 models
- Running inference on images to detect players (person class)
- Processing detection results and extracting relevant information
- Filtering detections by confidence and class
"""

import os
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple, Union
from pathlib import Path

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    print("⚠️ Ultralytics not available. Please install with: pip install ultralytics")
    ULTRALYTICS_AVAILABLE = False


class PlayerDetector:
    """
    Handles YOLOv8-based player detection for football match analysis.
    
    This class manages YOLO model loading, inference, and result processing
    specifically optimized for detecting players (person class) in football frames.
    """
    
    # COCO class names (YOLOv8 uses COCO dataset classes)
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
        'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
        'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
        'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush'
    ]
    
    # Person class ID in COCO dataset
    PERSON_CLASS_ID = 0
    # Sports ball class ID in COCO dataset
    SPORTS_BALL_CLASS_ID = 32
    
    def __init__(self, 
                 model_name: str = 'yolov8n.pt',
                 confidence_threshold: float = 0.5,
                 device: str = 'auto',
                 ball_confidence_threshold: float = 0.20):
        """
        Initialize the PlayerDetector.
        
        Args:
            model_name: YOLOv8 model to use ('yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', etc.)
            confidence_threshold: Minimum confidence score for player detections
            device: Device to run inference on ('auto', 'cpu', 'cuda', '0', '1', etc.)
            ball_confidence_threshold: Lower threshold for ball detection
        """
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError("Ultralytics package is required. Install with: pip install ultralytics")
        
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.ball_confidence_threshold = ball_confidence_threshold
        self.device = device
        self.model = None
        
        # Load the model
        self._load_model()
    
    def _load_model(self):
        """Load the YOLOv8 model."""
        try:
            print(f"🔄 Loading YOLOv8 model: {self.model_name}")
            self.model = YOLO(self.model_name)
            
            # Set device
            if self.device != 'auto':
                self.model.to(self.device)
            
            print(f"✅ Model loaded successfully on device: {self.model.device}")
            
            # Test inference to ensure model is working
            dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
            _ = self.model(dummy_image, verbose=False)
            print("✅ Model inference test passed")
            
        except Exception as e:
            print(f"❌ Error loading YOLOv8 model: {e}")
            raise
    
    def detect_players(self, 
                      image: np.ndarray,
                      return_all_detections: bool = False,
                      use_multi_scale: bool = True,
                      augment: bool = True) -> List[Dict]:
        """
        Detect players in an image with enhanced detection parameters.
        
        Args:
            image: Input image as numpy array (BGR format)
            return_all_detections: If True, return all detections; if False, only persons
            use_multi_scale: If True, use multiple scales for better detection
            augment: If True, use test-time augmentation for better accuracy
            
        Returns:
            List of detection dictionaries
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            # Run inference with enhanced parameters for better detection
            results = self.model(
                image, 
                conf=self.confidence_threshold,
                iou=0.4,  # Lower IoU threshold for crowded scenes
                verbose=False,
                augment=augment,  # Test-time augmentation
                agnostic_nms=True,  # Class-agnostic NMS
                max_det=50  # Allow more detections per image
            )
            
            # Process results
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    # Extract detection information
                    xyxy = boxes.xyxy.cpu().numpy()  # Bounding boxes in xyxy format
                    conf = boxes.conf.cpu().numpy()  # Confidence scores
                    cls = boxes.cls.cpu().numpy()   # Class IDs
                    
                    for i in range(len(xyxy)):
                        class_id = int(cls[i])
                        confidence = float(conf[i])
                        
                        # Filter by confidence threshold
                        if confidence < self.confidence_threshold:
                            continue
                        
                        # Filter by person class (unless returning all detections)
                        if not return_all_detections and class_id != self.PERSON_CLASS_ID:
                            continue
                        
                        # Extract bounding box coordinates
                        x1, y1, x2, y2 = xyxy[i]
                        
                        # Calculate center and dimensions
                        x_center = (x1 + x2) / 2
                        y_center = (y1 + y2) / 2
                        width = x2 - x1
                        height = y2 - y1
                        
                        # Create detection dictionary
                        detection = {
                            'class_id': class_id,
                            'class_name': self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else 'unknown',
                            'confidence': confidence,
                            'x1': float(x1),
                            'y1': float(y1),
                            'x2': float(x2),
                            'y2': float(y2),
                            'x_center': float(x_center),
                            'y_center': float(y_center),
                            'width': float(width),
                            'height': float(height),
                            'area': float(width * height)
                        }
                        
                        detections.append(detection)
            
            # Apply multi-scale detection if enabled
            if use_multi_scale and len(detections) < 15:  # If few detections, try multi-scale
                additional_detections = self._multi_scale_detection(image, return_all_detections)
                # Merge and deduplicate detections
                detections = self._merge_detections(detections, additional_detections)
            
            return detections
            
        except Exception as e:
            print(f"❌ Error during detection: {e}")
            return []
    
    def _multi_scale_detection(self, image: np.ndarray, return_all_detections: bool = False) -> List[Dict]:
        """
        Perform detection at multiple scales to catch players of different sizes.
        
        Args:
            image: Input image
            return_all_detections: Whether to return all detections or just persons
            
        Returns:
            List of additional detections
        """
        additional_detections = []
        scales = [0.8, 1.2]  # Try smaller and larger scales
        
        for scale in scales:
            try:
                # Resize image
                h, w = image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                scaled_image = cv2.resize(image, (new_w, new_h))
                
                # Run detection on scaled image
                scaled_results = self.model(
                    scaled_image,
                    conf=max(0.1, self.confidence_threshold - 0.1),  # Lower threshold for scaled detection
                    iou=0.3,
                    verbose=False,
                    max_det=30
                )
                
                # Process scaled results
                for result in scaled_results:
                    boxes = result.boxes
                    if boxes is not None:
                        xyxy = boxes.xyxy.cpu().numpy()
                        conf = boxes.conf.cpu().numpy()
                        cls = boxes.cls.cpu().numpy()
                        
                        for i in range(len(xyxy)):
                            class_id = int(cls[i])
                            confidence = float(conf[i])
                            
                            if not return_all_detections and class_id != self.PERSON_CLASS_ID:
                                continue
                                
                            # Scale coordinates back to original image size
                            x1, y1, x2, y2 = xyxy[i] / scale
                            
                            # Check if coordinates are within image bounds
                            if x1 < 0 or y1 < 0 or x2 >= w or y2 >= h:
                                continue
                            
                            x_center = (x1 + x2) / 2
                            y_center = (y1 + y2) / 2
                            width = x2 - x1
                            height = y2 - y1
                            
                            detection = {
                                'class_id': class_id,
                                'class_name': self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else 'unknown',
                                'confidence': confidence,
                                'x1': float(x1),
                                'y1': float(y1),
                                'x2': float(x2),
                                'y2': float(y2),
                                'x_center': float(x_center),
                                'y_center': float(y_center),
                                'width': float(width),
                                'height': float(height),
                                'area': float(width * height),
                                'scale': scale  # Mark as multi-scale detection
                            }
                            
                            additional_detections.append(detection)
                            
            except Exception as e:
                print(f"⚠️ Multi-scale detection failed at scale {scale}: {e}")
                continue
        
        return additional_detections
    
    def _merge_detections(self, detections1: List[Dict], detections2: List[Dict], iou_threshold: float = 0.3) -> List[Dict]:
        """
        Merge two lists of detections and remove duplicates based on IoU.
        
        Args:
            detections1: First list of detections
            detections2: Second list of detections
            iou_threshold: IoU threshold for considering detections as duplicates
            
        Returns:
            Merged list of detections
        """
        if not detections2:
            return detections1
        
        merged_detections = detections1.copy()
        
        for det2 in detections2:
            is_duplicate = False
            
            for det1 in detections1:
                # Calculate IoU
                iou = self._calculate_iou(det1, det2)
                if iou > iou_threshold:
                    is_duplicate = True
                    # Keep detection with higher confidence
                    if det2['confidence'] > det1['confidence']:
                        # Replace the lower confidence detection
                        idx = merged_detections.index(det1)
                        merged_detections[idx] = det2
                    break
            
            if not is_duplicate:
                merged_detections.append(det2)
        
        return merged_detections
    
    def _calculate_iou(self, det1: Dict, det2: Dict) -> float:
        """Calculate Intersection over Union (IoU) between two detections."""
        # Get coordinates
        x1_1, y1_1, x2_1, y2_1 = det1['x1'], det1['y1'], det1['x2'], det1['y2']
        x1_2, y1_2, x2_2, y2_2 = det2['x1'], det2['y1'], det2['x2'], det2['y2']
        
        # Calculate intersection
        x1_inter = max(x1_1, x1_2)
        y1_inter = max(y1_1, y1_2)
        x2_inter = min(x2_1, x2_2)
        y2_inter = min(y2_1, y2_2)
        
        if x2_inter <= x1_inter or y2_inter <= y1_inter:
            return 0.0
        
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def detect_players_batch(self, 
                           images: List[np.ndarray],
                           show_progress: bool = True) -> List[List[Dict]]:
        """
        Detect players in a batch of images.
        
        Args:
            images: List of images as numpy arrays
            show_progress: Whether to show progress bar
            
        Returns:
            List of detection lists (one per image)
        """
        all_detections = []
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(images, desc="Detecting players")
            except ImportError:
                iterator = images
                print(f"🔍 Processing {len(images)} images...")
        else:
            iterator = images
        
        for i, image in enumerate(iterator):
            detections = self.detect_players(image)
            all_detections.append(detections)
            
            if not show_progress and i % 10 == 0:
                print(f"   Processed {i+1}/{len(images)} images")
        
        return all_detections
    
    def filter_detections(self, 
                         detections: List[Dict],
                         min_confidence: Optional[float] = None,
                         min_area: Optional[float] = None,
                         max_area: Optional[float] = None,
                         center_region_only: bool = False,
                         image_width: int = 1280,
                         image_height: int = 720) -> List[Dict]:
        """
        Filter detections based on various criteria.
        
        Args:
            detections: List of detection dictionaries
            min_confidence: Minimum confidence threshold
            min_area: Minimum bounding box area
            max_area: Maximum bounding box area
            center_region_only: If True, only keep detections in center 80% of image
            image_width: Image width for center region calculation
            image_height: Image height for center region calculation
            
        Returns:
            Filtered list of detections
        """
        filtered = []
        
        for detection in detections:
            # Confidence filter
            if min_confidence and detection['confidence'] < min_confidence:
                continue
            
            # Area filters
            area = detection['area']
            if min_area and area < min_area:
                continue
            if max_area and area > max_area:
                continue
            
            # Center region filter (useful for excluding crowd/audience)
            if center_region_only:
                x_center = detection['x_center']
                y_center = detection['y_center']
                
                # Define center region (80% of image)
                margin_x = image_width * 0.1
                margin_y = image_height * 0.1
                
                if (x_center < margin_x or x_center > image_width - margin_x or
                    y_center < margin_y or y_center > image_height - margin_y):
                    continue
            
            filtered.append(detection)
        
        return filtered
    
    def filter_football_players(self, 
                               detections: List[Dict],
                               image_width: int = 1280,
                               image_height: int = 720) -> List[Dict]:
        """
        Smart filtering specifically designed for football player detection.
        
        Args:
            detections: List of detection dictionaries
            image_width: Image width
            image_height: Image height
            
        Returns:
            Filtered list of detections optimized for football players
        """
        if not detections:
            return []
        
        filtered_detections = []
        
        for detection in detections:
            # Basic validation
            if detection.get('class_id') != self.PERSON_CLASS_ID:
                continue
            
            confidence = detection.get('confidence', 0)
            width = detection.get('width', 0)
            height = detection.get('height', 0)
            area = detection.get('area', 0)
            x_center = detection.get('x_center', 0)
            y_center = detection.get('y_center', 0)
            
            # Dynamic confidence threshold based on size
            # Smaller players (more distant) get lower confidence threshold
            size_ratio = area / (image_width * image_height)
            if size_ratio < 0.001:  # Very small players (distant)
                min_conf = 0.1
            elif size_ratio < 0.005:  # Small players
                min_conf = 0.15
            elif size_ratio < 0.02:  # Medium players
                min_conf = 0.2
            else:  # Large players (close)
                min_conf = 0.25
            
            if confidence < min_conf:
                continue
            
            # Aspect ratio check (football players should be roughly vertical)
            if height > 0 and width > 0:
                aspect_ratio = height / width
                # Accept aspect ratios between 1.2 and 4.0 (typical for standing players)
                if aspect_ratio < 1.0 or aspect_ratio > 5.0:
                    continue
            
            # Size-based filtering with more permissive bounds
            if area < 30:  # Very small areas are likely noise
                continue
            if area > image_width * image_height * 0.15:  # Extremely large areas are likely wrong
                continue
            
            # Position-based filtering (exclude extreme edges where crowd might be)
            edge_margin = 0.02  # 2% margin from edges
            if (x_center < image_width * edge_margin or 
                x_center > image_width * (1 - edge_margin) or
                y_center < image_height * edge_margin or 
                y_center > image_height * (1 - edge_margin)):
                # Apply stricter confidence threshold for edge detections
                if confidence < min_conf + 0.1:
                    continue
            
            # Check if detection is in reasonable football field position
            # Lower half of image is more likely to contain players on field
            field_weight = 1.0
            if y_center > image_height * 0.3:  # Lower part of image
                field_weight = 0.9  # Lower confidence requirement
            else:  # Upper part (might be crowd/stands)
                field_weight = 1.1  # Higher confidence requirement
            
            adjusted_min_conf = min_conf * field_weight
            if confidence < adjusted_min_conf:
                continue
            
            # All checks passed
            filtered_detections.append(detection)
        
        return filtered_detections
    
    def non_max_suppression(self, 
                           detections: List[Dict],
                           iou_threshold: float = 0.5) -> List[Dict]:
        """
        Apply Non-Maximum Suppression to remove overlapping detections.
        
        Args:
            detections: List of detection dictionaries
            iou_threshold: IoU threshold for NMS
            
        Returns:
            Filtered list of detections after NMS
        """
        if not detections:
            return []
        
        # Extract coordinates and scores
        boxes = np.array([[d['x1'], d['y1'], d['x2'], d['y2']] for d in detections])
        scores = np.array([d['confidence'] for d in detections])
        
        # Apply NMS using OpenCV
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), 
            scores.tolist(), 
            self.confidence_threshold, 
            iou_threshold
        )
        
        # Return filtered detections
        if len(indices) > 0:
            indices = indices.flatten()
            return [detections[i] for i in indices]
        else:
            return []
    
    def get_detection_summary(self, detections: List[Dict]) -> Dict:
        """
        Generate summary statistics for detections.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Dictionary containing summary statistics
        """
        if not detections:
            return {
                'total_detections': 0,
                'avg_confidence': 0,
                'confidence_range': (0, 0)
            }
        
        confidences = [d['confidence'] for d in detections]
        areas = [d['area'] for d in detections]
        
        return {
            'total_detections': len(detections),
            'avg_confidence': np.mean(confidences),
            'confidence_range': (min(confidences), max(confidences)),
            'avg_area': np.mean(areas),
            'area_range': (min(areas), max(areas)),
            'persons_only': all(d['class_id'] == self.PERSON_CLASS_ID for d in detections)
        }
    
    def visualize_detections(self, 
                           image: np.ndarray,
                           detections: List[Dict],
                           show_confidence: bool = True,
                           show_class: bool = True) -> np.ndarray:
        """
        Draw detection results on an image.
        
        Args:
            image: Input image
            detections: List of detection dictionaries
            show_confidence: Whether to show confidence scores
            show_class: Whether to show class names
            
        Returns:
            Image with detection overlays
        """
        result_image = image.copy()
        
        for i, detection in enumerate(detections):
            # Get coordinates
            x1 = int(detection['x1'])
            y1 = int(detection['y1'])
            x2 = int(detection['x2'])
            y2 = int(detection['y2'])
            
            # Choose color based on class (green for person, blue for others)
            color = (0, 255, 0) if detection['class_id'] == self.PERSON_CLASS_ID else (255, 0, 0)
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            label_parts = []
            if show_class:
                label_parts.append(detection['class_name'])
            if show_confidence:
                label_parts.append(f"{detection['confidence']:.2f}")
            
            if label_parts:
                label = " ".join(label_parts)
                
                # Get text size
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 1
                (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)
                
                # Draw text background
                cv2.rectangle(result_image, 
                             (x1, y1 - text_height - 10),
                             (x1 + text_width, y1),
                             color, -1)
                
                # Draw text
                cv2.putText(result_image, label, (x1, y1 - 5),
                           font, font_scale, (255, 255, 255), thickness)
        
        return result_image
    
    def detect_ball(self, image: np.ndarray) -> List[Dict]:
        """
        Detect football (sports ball) in image with specialized filtering.
        
        Args:
            image: Input image (BGR)
            
        Returns:
            List of ball detection dicts
        """
        try:
            # Run inference with lower confidence for ball
            results = self.model(
                image,
                conf=self.ball_confidence_threshold,
                iou=0.3,
                verbose=False,
                max_det=10  # Unlikely to have more than 10 balls
            )
            
            ball_detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    conf = boxes.conf.cpu().numpy()
                    cls = boxes.cls.cpu().numpy()
                    
                    for i in range(len(xyxy)):
                        class_id = int(cls[i])
                        
                        # Filter for sports ball class
                        if class_id != self.SPORTS_BALL_CLASS_ID:
                            continue
                        
                        confidence = float(conf[i])
                        x1, y1, x2, y2 = xyxy[i]
                        
                        # Ball-specific filtering
                        width = x2 - x1
                        height = y2 - y1
                        area = width * height
                        
                        # Football should be relatively small and circular (aspect ratio ~1)
                        if width > 0 and height > 0:
                            aspect_ratio = max(width, height) / min(width, height)
                            if aspect_ratio > 2.0:  # Too elongated
                                continue
                        
                        # Size constraints (ball shouldn't be huge or tiny)
                        image_area = image.shape[0] * image.shape[1]
                        relative_size = area / image_area
                        if relative_size < 0.00005 or relative_size > 0.01:
                            continue
                        
                        detection = {
                            'class_id': class_id,
                            'class_name': 'ball',
                            'confidence': confidence,
                            'x1': float(x1),
                            'y1': float(y1),
                            'x2': float(x2),
                            'y2': float(y2),
                            'x_center': float((x1 + x2) / 2),
                            'y_center': float((y1 + y2) / 2),
                            'width': float(width),
                            'height': float(height),
                            'area': float(area)
                        }
                        
                        ball_detections.append(detection)
            
            # Sort by confidence and return top detection
            ball_detections.sort(key=lambda x: x['confidence'], reverse=True)
            return ball_detections[:1]  # Return only highest confidence ball
            
        except Exception as e:
            print(f"⚠️ Ball detection error: {e}")
            return []
    
    def classify_teams(self, image: np.ndarray, player_detections: List[Dict], 
                      n_clusters: int = 3) -> List[Dict]:
        """
        Classify players into teams using jersey color clustering.
        
        Args:
            image: Full frame (BGR)
            player_detections: List of player detections
            n_clusters: Number of clusters (2 teams + 1 referee/other)
            
        Returns:
            Updated detections with 'team' field (0, 1, or -1 for referee)
        """
        if len(player_detections) < n_clusters:
            # Not enough players to cluster
            for det in player_detections:
                det['team'] = -1
            return player_detections
        
        try:
            from sklearn.cluster import KMeans
            
            # Extract jersey colors from upper torso region
            jersey_colors = []
            valid_detections = []
            
            for det in player_detections:
                x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
                
                # Clamp to image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(image.shape[1], x2)
                y2 = min(image.shape[0], y2)
                
                # Extract upper 40% of bbox (torso region)
                height = y2 - y1
                torso_y2 = int(y1 + height * 0.4)
                
                roi = image[y1:torso_y2, x1:x2]
                
                if roi.size == 0:
                    continue
                
                # Get dominant color using mean
                mean_color = cv2.mean(roi)[:3]  # BGR
                
                # Convert to HSV for better color separation
                bgr_pixel = np.uint8([[mean_color]])
                hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
                
                jersey_colors.append(hsv_pixel)
                valid_detections.append(det)
            
            if len(jersey_colors) < n_clusters:
                for det in player_detections:
                    det['team'] = -1
                return player_detections
            
            # Cluster jersey colors
            jersey_colors_np = np.array(jersey_colors)
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(jersey_colors_np)
            
            # Assign cluster labels
            for det, label in zip(valid_detections, cluster_labels):
                det['cluster'] = int(label)
            
            # Identify referee cluster (smallest cluster typically)
            cluster_counts = np.bincount(cluster_labels)
            referee_cluster = np.argmin(cluster_counts)
            
            # Assign teams (0 and 1) and referee (-1)
            team_clusters = [i for i in range(n_clusters) if i != referee_cluster]
            
            for det in valid_detections:
                cluster = det['cluster']
                if cluster == referee_cluster:
                    det['team'] = -1  # Referee
                elif cluster == team_clusters[0]:
                    det['team'] = 0
                else:
                    det['team'] = 1
                del det['cluster']  # Remove temporary field
            
            return player_detections
            
        except ImportError:
            print("⚠️ sklearn not available for team classification")
            for det in player_detections:
                det['team'] = -1
            return player_detections
        except Exception as e:
            print(f"⚠️ Team classification error: {e}")
            for det in player_detections:
                det['team'] = -1
            return player_detections
    
    def filter_referees(self, player_detections: List[Dict], 
                       image: Optional[np.ndarray] = None) -> Tuple[List[Dict], List[Dict]]:
        """
        Filter out referee detections from players.
        
        Args:
            player_detections: List of player detections with optional 'team' field
            image: Optional image for color-based filtering
            
        Returns:
            (players, referees) tuple of detection lists
        """
        players = []
        referees = []
        
        for det in player_detections:
            # Check if already classified as referee
            if det.get('team') == -1:
                referees.append(det)
            else:
                # Additional heuristics: referees are typically alone (not clustered with team)
                # This is a simple fallback if team classification wasn't run
                players.append(det)
        
        return players, referees
    
    def detect_all(self, image: np.ndarray, classify_teams: bool = True) -> Dict:
        """
        Detect players, ball, and classify teams in one call.
        
        Args:
            image: Input image (BGR)
            classify_teams: Whether to run team classification
            
        Returns:
            Dict with 'players', 'ball', and optionally team assignments
        """
        # Detect players
        player_detections = self.detect_players(image)
        player_detections = self.filter_football_players(player_detections, 
                                                         image.shape[1], 
                                                         image.shape[0])
        
        # Classify teams
        if classify_teams and len(player_detections) >= 3:
            player_detections = self.classify_teams(image, player_detections)
        else:
            for det in player_detections:
                det['team'] = -1
        
        # Filter referees
        players, referees = self.filter_referees(player_detections, image)
        
        # Detect ball
        ball_detections = self.detect_ball(image)
        
        return {
            'players': players,
            'referees': referees,
            'ball': ball_detections[0] if ball_detections else None,
            'total_detections': len(players) + len(referees) + len(ball_detections)
        }


if __name__ == "__main__":
    # Example usage and testing
    print("🧪 Testing PlayerDetector functionality...")
    
    if not ULTRALYTICS_AVAILABLE:
        print("❌ Cannot test without ultralytics package")
        exit(1)
    
    try:
        # Initialize detector
        print("\n🔧 Initializing detector...")
        detector = PlayerDetector(model_name='yolov8n.pt', confidence_threshold=0.3)
        
        # Create a test image
        print("\n🖼️ Creating test image...")
        test_image = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        
        # Test detection
        print("\n🔍 Testing detection...")
        detections = detector.detect_players(test_image)
        print(f"   Found {len(detections)} detections")
        
        # Test summary
        if detections:
            summary = detector.get_detection_summary(detections)
            print(f"   Detection summary: {summary}")
        
        print("\n✅ PlayerDetector testing completed!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        print("   This is normal if YOLOv8 model needs to be downloaded first")