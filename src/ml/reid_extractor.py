"""
OSNet ReID Feature Extractor for Persistent Player Identity
Extracts appearance embeddings and maintains player gallery for ID association
"""

import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from typing import List, Dict, Optional, Tuple
from src.config import config_enhanced as cfg


class SimpleReIDExtractor:
    """
    Simplified ReID extractor using color histograms
    (Fallback when OSNet model not available)
    """
    
    def __init__(self):
        self.feature_dim = 128
        
    def extract_features(self, image, bbox):
        """
        Extract color histogram features from bbox region
        
        Args:
            image: Full frame (H, W, 3) in BGR
            bbox: [x1, y1, x2, y2]
            
        Returns:
            Feature vector of shape (feature_dim,)
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # Clamp to image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        # Extract bbox region
        roi = image[y1:y2, x1:x2]
        
        if roi.size == 0:
            return np.zeros(self.feature_dim)
        
        # Compute color histograms for each channel
        hist_b = np.histogram(roi[:, :, 0], bins=16, range=(0, 256))[0]
        hist_g = np.histogram(roi[:, :, 1], bins=16, range=(0, 256))[0]
        hist_r = np.histogram(roi[:, :, 2], bins=16, range=(0, 256))[0]
        
        # Compute HSV histogram
        try:
            import cv2
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            hist_h = np.histogram(hsv[:, :, 0], bins=16, range=(0, 180))[0]
            hist_s = np.histogram(hsv[:, :, 1], bins=16, range=(0, 256))[0]
            hist_v = np.histogram(hsv[:, :, 2], bins=16, range=(0, 256))[0]
            
            # Concatenate all histograms
            features = np.concatenate([hist_b, hist_g, hist_r, hist_h, hist_s, hist_v])
        except:
            features = np.concatenate([hist_b, hist_g, hist_r])
        
        # Normalize
        features = features / (np.sum(features) + 1e-6)
        
        # Pad or truncate to feature_dim
        if len(features) < self.feature_dim:
            features = np.pad(features, (0, self.feature_dim - len(features)))
        else:
            features = features[:self.feature_dim]
        
        return features.astype(np.float32)


class OSNetReIDExtractor:
    """
    OSNet-based ReID feature extractor
    Uses pretrained OSNet model for robust appearance features
    """
    
    def __init__(self, model_path=None, device='cuda'):
        """
        Initialize OSNet extractor
        
        Args:
            model_path: Path to OSNet weights (if None, uses SimpleReIDExtractor)
            device: 'cuda' or 'cpu'
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.feature_dim = cfg.REID_FEATURE_DIM
        
        # Try to load OSNet
        self.model = None
        if model_path:
            try:
                import torchreid
                self.model = torchreid.models.build_model(
                    name='osnet_x1_0',
                    num_classes=1000,
                    pretrained=True
                )
                self.model = self.model.to(self.device)
                self.model.eval()
                print(f"✅ OSNet model loaded on {self.device}")
            except Exception as e:
                print(f"⚠️ OSNet loading failed: {e}")
                print("Falling back to color histogram features")
        
        # Fallback to simple extractor
        if self.model is None:
            self.simple_extractor = SimpleReIDExtractor()
            self.feature_dim = self.simple_extractor.feature_dim
            print("Using SimpleReIDExtractor (color histograms)")
    
    def preprocess(self, image, bbox):
        """
        Preprocess bbox region for OSNet
        
        Args:
            image: Full frame (H, W, 3) BGR
            bbox: [x1, y1, x2, y2]
            
        Returns:
            Tensor of shape (1, 3, 256, 128)
        """
        import cv2
        
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        roi = image[y1:y2, x1:x2]
        
        if roi.size == 0:
            roi = np.zeros((64, 32, 3), dtype=np.uint8)
        
        # Resize to OSNet input size
        roi = cv2.resize(roi, (128, 256))
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        
        # Normalize
        roi = roi.astype(np.float32) / 255.0
        roi = (roi - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        
        # To tensor (C, H, W)
        roi = torch.from_numpy(roi.transpose(2, 0, 1)).float()
        roi = roi.unsqueeze(0)  # Add batch dimension
        
        return roi
    
    def extract_features(self, image, bbox):
        """
        Extract ReID features from bbox
        
        Args:
            image: Frame (H, W, 3) BGR
            bbox: [x1, y1, x2, y2]
            
        Returns:
            Feature vector of shape (feature_dim,)
        """
        if self.model is None:
            return self.simple_extractor.extract_features(image, bbox)
        
        try:
            # Preprocess
            roi_tensor = self.preprocess(image, bbox).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model(roi_tensor)
            
            # Convert to numpy
            features = features.cpu().numpy().flatten()
            
            # L2 normalize
            features = features / (np.linalg.norm(features) + 1e-6)
            
            return features.astype(np.float32)
        
        except Exception as e:
            print(f"⚠️ Feature extraction failed: {e}")
            return np.zeros(self.feature_dim, dtype=np.float32)
    
    def extract_batch(self, image, bboxes):
        """
        Extract features for multiple bboxes
        
        Args:
            image: Frame (H, W, 3)
            bboxes: List of [x1, y1, x2, y2]
            
        Returns:
            Array of shape (N, feature_dim)
        """
        if len(bboxes) == 0:
            return np.empty((0, self.feature_dim))
        
        features = []
        for bbox in bboxes:
            feat = self.extract_features(image, bbox)
            features.append(feat)
        
        return np.array(features)


class PlayerGallery:
    """
    Maintains gallery of player embeddings for ReID matching
    """
    
    def __init__(self, max_gallery_size=cfg.REID_GALLERY_SIZE):
        self.max_gallery_size = max_gallery_size
        self.galleries = defaultdict(list)  # track_id -> [embeddings]
        self.track_metadata = {}  # track_id -> {'team': 0/1, 'jersey': color}
        
    def add_embedding(self, track_id, embedding, metadata=None):
        """Add embedding to player gallery"""
        if track_id not in self.galleries:
            self.galleries[track_id] = []
            
        self.galleries[track_id].append(embedding)
        
        # Keep only recent embeddings
        if len(self.galleries[track_id]) > self.max_gallery_size:
            self.galleries[track_id] = self.galleries[track_id][-self.max_gallery_size:]
        
        # Update metadata
        if metadata:
            self.track_metadata[track_id] = metadata
    
    def get_average_embedding(self, track_id):
        """Get average embedding for a track"""
        if track_id not in self.galleries or len(self.galleries[track_id]) == 0:
            return None
        
        embeddings = np.array(self.galleries[track_id])
        avg_embedding = np.mean(embeddings, axis=0)
        
        # L2 normalize
        avg_embedding = avg_embedding / (np.linalg.norm(avg_embedding) + 1e-6)
        
        return avg_embedding
    
    def compute_similarity(self, embedding1, embedding2):
        """Compute cosine similarity between embeddings"""
        return np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2) + 1e-6
        )
    
    def find_best_match(self, embedding, exclude_ids=None):
        """
        Find best matching track for an embedding
        
        Args:
            embedding: Query embedding
            exclude_ids: Track IDs to exclude from matching
            
        Returns:
            (best_track_id, similarity_score)
        """
        if exclude_ids is None:
            exclude_ids = set()
        
        best_match = None
        best_score = -1
        
        for track_id in self.galleries:
            if track_id in exclude_ids:
                continue
            
            avg_embedding = self.get_average_embedding(track_id)
            if avg_embedding is None:
                continue
            
            score = self.compute_similarity(embedding, avg_embedding)
            
            if score > best_score:
                best_score = score
                best_match = track_id
        
        return best_match, best_score
    
    def remove_track(self, track_id):
        """Remove track from gallery"""
        if track_id in self.galleries:
            del self.galleries[track_id]
        if track_id in self.track_metadata:
            del self.track_metadata[track_id]


class ReIDAssociator:
    """
    Combines tracking with ReID for robust ID association
    Handles ID switches and track recovery
    """
    
    def __init__(self, reid_extractor=None):
        self.reid_extractor = reid_extractor or OSNetReIDExtractor()
        self.gallery = PlayerGallery()
        self.active_tracks = set()
        self.id_switch_history = []
        
    def update(self, image, tracks):
        """
        Update ReID gallery and resolve ID switches
        
        Args:
            image: Current frame (H, W, 3) BGR
            tracks: List of dicts with 'track_id', 'bbox', etc.
            
        Returns:
            Updated tracks with corrected IDs
        """
        current_ids = set()
        
        for track in tracks:
            track_id = track['track_id']
            bbox = track['bbox']
            current_ids.add(track_id)
            
            # Extract features
            embedding = self.reid_extractor.extract_features(image, bbox)
            
            # Check for ID switch
            if track_id in self.gallery.galleries:
                # Compare with gallery
                gallery_emb = self.gallery.get_average_embedding(track_id)
                similarity = self.gallery.compute_similarity(embedding, gallery_emb)
                
                if similarity < cfg.REID_SWITCH_THRESHOLD:
                    # Possible ID switch, find better match
                    best_match, best_score = self.gallery.find_best_match(
                        embedding, exclude_ids={track_id}
                    )
                    
                    if best_score > cfg.REID_MATCH_THRESHOLD:
                        # Switch detected
                        old_id = track_id
                        new_id = best_match
                        track['track_id'] = new_id
                        track['id_switched'] = True
                        
                        self.id_switch_history.append({
                            'old_id': old_id,
                            'new_id': new_id,
                            'similarity': best_score
                        })
                        
                        print(f"⚠️ ID switch detected: {old_id} → {new_id} (sim={best_score:.3f})")
            
            # Add to gallery
            self.gallery.add_embedding(track['track_id'], embedding)
        
        # Clean up lost tracks
        lost_ids = self.active_tracks - current_ids
        for lost_id in lost_ids:
            # Keep in gallery for potential recovery
            pass
        
        self.active_tracks = current_ids
        
        return tracks
    
    def get_embedding(self, image, bbox):
        """Extract embedding for a bbox"""
        return self.reid_extractor.extract_features(image, bbox)
    
    def get_id_switches(self):
        """Get history of ID switches"""
        return self.id_switch_history
    
    def reset(self):
        """Reset gallery and history"""
        self.gallery = PlayerGallery()
        self.active_tracks.clear()
        self.id_switch_history.clear()


if __name__ == "__main__":
    # Test ReID extractor
    print("Testing ReID Extractor...")
    
    # Create dummy image
    import cv2
    image = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    
    # Test simple extractor
    simple_extractor = SimpleReIDExtractor()
    bbox1 = [100, 100, 150, 200]
    features1 = simple_extractor.extract_features(image, bbox1)
    print(f"Simple features shape: {features1.shape}")
    print(f"Feature norm: {np.linalg.norm(features1):.4f}")
    
    # Test gallery
    gallery = PlayerGallery()
    gallery.add_embedding(1, features1)
    
    bbox2 = [105, 105, 155, 205]  # Slightly different
    features2 = simple_extractor.extract_features(image, bbox2)
    gallery.add_embedding(1, features2)
    
    avg_emb = gallery.get_average_embedding(1)
    print(f"Average embedding shape: {avg_emb.shape}")
    
    # Test similarity
    similarity = gallery.compute_similarity(features1, features2)
    print(f"Similarity between bbox1 and bbox2: {similarity:.4f}")
    
    # Test ReID associator
    associator = ReIDAssociator()
    tracks = [
        {'track_id': 1, 'bbox': [100, 100, 150, 200]},
        {'track_id': 2, 'bbox': [300, 150, 350, 250]}
    ]
    
    updated_tracks = associator.update(image, tracks)
    print(f"Updated {len(updated_tracks)} tracks")
    
    print("✅ ReID test complete!")
