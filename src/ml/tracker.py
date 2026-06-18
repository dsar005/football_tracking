"""
ByteTrack Multi-Object Tracker with Kalman Filtering
Implements two-stage association for robust tracking in sparse frame sequences
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter
from collections import defaultdict
from typing import List, Tuple, Optional, Dict
from src.config import config_enhanced as cfg


class KalmanBoxTracker:
    """7-state Kalman filter for player tracking: [x, y, w, h, vx, vy, vh]"""
    
    count = 0
    
    def __init__(self, bbox, class_id=0, confidence=1.0):
        """
        Initialize tracker with bounding box [x1, y1, x2, y2]
        """
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],  # x += vx
            [0, 1, 0, 0, 0, 1, 0],  # y += vy
            [0, 0, 1, 0, 0, 0, 1],  # w += vw (aspect change)
            [0, 0, 0, 1, 0, 0, 0],  # h (constant)
            [0, 0, 0, 0, 1, 0, 0],  # vx (constant velocity)
            [0, 0, 0, 0, 0, 1, 0],  # vy
            [0, 0, 0, 0, 0, 0, 1]   # vw
        ])
        
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        # Process noise (how much we expect state to change)
        self.kf.Q[4:, 4:] *= cfg.KALMAN_Q_VELOCITY  # Velocity uncertainty
        self.kf.Q[:4, :4] *= cfg.KALMAN_Q_POSITION  # Position uncertainty
        
        # Measurement noise (measurement uncertainty)
        self.kf.R *= cfg.KALMAN_R_MEASUREMENT
        
        # Covariance matrix
        self.kf.P[4:, 4:] *= cfg.KALMAN_P_VELOCITY_INIT  # High velocity uncertainty initially
        self.kf.P[:4, :4] *= cfg.KALMAN_P_POSITION_INIT
        
        # Initialize state [cx, cy, w, h, 0, 0, 0]
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        self.kf.x[:4] = np.array([cx, cy, w, h]).reshape((4, 1))
        
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.class_id = class_id
        self.confidence = confidence
        self.history = []
        
    def update(self, bbox, confidence=None):
        """Update tracker with new detection"""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        
        if confidence is not None:
            self.confidence = confidence
            
        # Convert bbox to measurement
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        self.kf.update(np.array([cx, cy, w, h]).reshape((4, 1)))
        
    def predict(self):
        """Advance state estimate"""
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self.get_state())
        return self.history[-1]
        
    def get_state(self):
        """Get current bounding box [x1, y1, x2, y2]"""
        cx, cy, w, h = self.kf.x[:4].flatten()
        return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
    
    def get_velocity(self):
        """Get velocity in pixels/frame"""
        return self.kf.x[4:6].flatten()


class BallTracker:
    """6-state Kalman filter for ball tracking: [x, y, vx, vy, ax, ay]"""
    
    def __init__(self, position):
        """Initialize with 2D position [x, y]"""
        self.kf = KalmanFilter(dim_x=6, dim_z=2)
        
        # State transition (constant acceleration model)
        dt = 1.0  # Frame interval
        self.kf.F = np.array([
            [1, 0, dt, 0, 0.5*dt**2, 0],
            [0, 1, 0, dt, 0, 0.5*dt**2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])
        
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0]
        ])
        
        # Higher process noise for ball (more erratic motion)
        self.kf.Q[:2, :2] *= cfg.BALL_Q_POSITION
        self.kf.Q[2:4, 2:4] *= cfg.BALL_Q_VELOCITY
        self.kf.Q[4:, 4:] *= cfg.BALL_Q_ACCELERATION
        
        self.kf.R *= cfg.BALL_R_MEASUREMENT
        
        # Initialize state
        self.kf.x[:2] = np.array(position).reshape((2, 1))
        self.kf.P *= cfg.BALL_P_INIT
        
        self.time_since_update = 0
        self.hits = 1
        self.lost_count = 0
        
    def update(self, position):
        """Update with new ball detection"""
        self.kf.update(np.array(position).reshape((2, 1)))
        self.time_since_update = 0
        self.hits += 1
        self.lost_count = 0
        
    def predict(self):
        """Predict next position"""
        self.kf.predict()
        self.time_since_update += 1
        if self.time_since_update > 0:
            self.lost_count += 1
        return self.get_position()
        
    def get_position(self):
        """Get current position [x, y]"""
        return self.kf.x[:2].flatten()
    
    def get_velocity(self):
        """Get velocity in pixels/frame"""
        return self.kf.x[2:4].flatten()
    
    def is_lost(self):
        """Check if ball tracking is lost"""
        return self.lost_count > cfg.BALL_MAX_LOST_FRAMES


def iou_batch(bboxes1, bboxes2):
    """Compute IoU between two sets of bounding boxes"""
    bboxes1 = np.expand_dims(bboxes1, 1)
    bboxes2 = np.expand_dims(bboxes2, 0)
    
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    intersection = w * h
    
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
    union = area1 + area2 - intersection
    
    return intersection / np.maximum(union, 1e-6)


def linear_assignment(cost_matrix, thresh):
    """Solve linear assignment problem with Hungarian algorithm"""
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches = []
    unmatched_rows = []
    unmatched_cols = []
    
    for i in range(cost_matrix.shape[0]):
        if i not in row_ind:
            unmatched_rows.append(i)
    
    for j in range(cost_matrix.shape[1]):
        if j not in col_ind:
            unmatched_cols.append(j)
    
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] > thresh:
            unmatched_rows.append(r)
            unmatched_cols.append(c)
        else:
            matches.append([r, c])
    
    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.array(matches)
    
    return matches, tuple(unmatched_rows), tuple(unmatched_cols)


class ByteTracker:
    """
    ByteTrack implementation for multi-object tracking
    Two-stage association: high-confidence → low-confidence
    """
    
    def __init__(self, track_thresh=cfg.TRACK_HIGH_THRESH, match_thresh=cfg.TRACK_MATCH_THRESH):
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.frame_id = 0
        self.tracked_tracks = []  # Active tracks
        self.lost_tracks = []     # Recently lost tracks
        self.removed_tracks = []  # Permanently removed tracks
        
    def update(self, detections, reid_embeddings=None):
        """
        Update tracker with new detections
        
        Args:
            detections: List of [x1, y1, x2, y2, confidence, class_id]
            reid_embeddings: Optional ReID embeddings for each detection
            
        Returns:
            List of active tracks with [x1, y1, x2, y2, track_id, class_id, confidence]
        """
        self.frame_id += 1
        
        # Separate high and low confidence detections
        if len(detections) > 0:
            detections = np.array(detections)
            high_det = detections[detections[:, 4] >= self.track_thresh]
            low_det = detections[detections[:, 4] < self.track_thresh]
        else:
            high_det = np.empty((0, 6))
            low_det = np.empty((0, 6))
        
        # Predict all tracks
        for track in self.tracked_tracks + self.lost_tracks:
            track.predict()
        
        # Stage 1: Match high-confidence detections with tracked tracks
        matches1, unmatched_tracks1, unmatched_dets1 = self._match(
            self.tracked_tracks, high_det, thresh=self.match_thresh
        )
        
        # Update matched tracks
        for track_idx, det_idx in matches1:
            self.tracked_tracks[track_idx].update(
                high_det[det_idx, :4],
                confidence=high_det[det_idx, 4]
            )
        
        # Stage 2: Match remaining tracks with low-confidence detections
        remaining_tracks = [self.tracked_tracks[i] for i in unmatched_tracks1]
        matches2, unmatched_tracks2, unmatched_dets2 = self._match(
            remaining_tracks, low_det, thresh=0.5  # More lenient for low conf
        )
        
        # Update matched tracks from stage 2
        for track_idx, det_idx in matches2:
            remaining_tracks[track_idx].update(
                low_det[det_idx, :4],
                confidence=low_det[det_idx, 4]
            )
        
        # Stage 3: Match lost tracks with remaining high-confidence detections
        unmatched_high = [high_det[i] for i in unmatched_dets1]
        matches3, unmatched_lost, unmatched_dets3 = self._match(
            self.lost_tracks, unmatched_high, thresh=self.match_thresh
        )
        
        # Recover lost tracks
        for track_idx, det_idx in matches3:
            track = self.lost_tracks[track_idx]
            track.update(unmatched_high[det_idx][:4], confidence=unmatched_high[det_idx][4])
            self.tracked_tracks.append(track)
        
        # Remove recovered tracks from lost_tracks
        self.lost_tracks = [t for i, t in enumerate(self.lost_tracks) if i not in [m[0] for m in matches3]]
        
        # Initialize new tracks from unmatched high-confidence detections
        for det_idx in unmatched_dets3:
            det = unmatched_high[det_idx]
            new_track = KalmanBoxTracker(det[:4], class_id=int(det[5]), confidence=det[4])
            self.tracked_tracks.append(new_track)
        
        # Move lost tracks to removed if too old
        tracks_to_remove = []
        for track in self.tracked_tracks:
            if track.time_since_update > cfg.TRACK_MAX_AGE:
                self.lost_tracks.append(track)
                tracks_to_remove.append(track)
        
        self.tracked_tracks = [t for t in self.tracked_tracks if t not in tracks_to_remove]
        
        # Remove tracks that have been lost too long
        self.lost_tracks = [t for t in self.lost_tracks if t.time_since_update <= cfg.TRACK_MAX_AGE * 2]
        
        # Return active tracks
        output_tracks = []
        for track in self.tracked_tracks:
            if track.time_since_update == 0:  # Only return tracks with recent updates
                bbox = track.get_state()
                output_tracks.append({
                    'bbox': bbox,
                    'track_id': track.id,
                    'class_id': track.class_id,
                    'confidence': track.confidence,
                    'velocity': track.get_velocity(),
                    'hits': track.hits,
                    'age': track.age
                })
        
        return output_tracks
    
    def _match(self, tracks, detections, thresh):
        """Match tracks to detections using IoU"""
        if len(tracks) == 0 or len(detections) == 0:
            return np.empty((0, 2), dtype=int), tuple(range(len(tracks))), tuple(range(len(detections)))
        
        # Get predicted bboxes from tracks
        track_bboxes = np.array([t.get_state() for t in tracks])
        det_bboxes = detections[:, :4]
        
        # Compute IoU cost matrix
        iou_matrix = iou_batch(track_bboxes, det_bboxes)
        cost_matrix = 1 - iou_matrix  # Convert to cost (lower is better)
        
        # Solve assignment
        matches, unmatched_tracks, unmatched_dets = linear_assignment(cost_matrix, thresh)
        
        return matches, unmatched_tracks, unmatched_dets
    
    def get_tracked_objects(self):
        """Get all currently tracked objects"""
        return self.tracked_tracks


class MultiObjectTracker:
    """
    Complete tracking system for players and ball
    Integrates ByteTrack for players and specialized ball tracking
    """
    
    def __init__(self):
        self.player_tracker = ByteTracker(
            track_thresh=cfg.TRACK_HIGH_THRESH,
            match_thresh=cfg.TRACK_MATCH_THRESH
        )
        self.ball_tracker = None
        self.frame_count = 0
        self.track_history = defaultdict(list)  # track_id -> [positions]
        
    def update(self, player_detections, ball_detections=None, reid_embeddings=None):
        """
        Update all trackers
        
        Args:
            player_detections: List of [x1, y1, x2, y2, confidence, class_id]
            ball_detections: List of [x1, y1, x2, y2, confidence] for balls
            reid_embeddings: Optional ReID embeddings
            
        Returns:
            Dict with 'players' and 'ball' tracking results
        """
        self.frame_count += 1
        
        # Update player tracking
        player_tracks = self.player_tracker.update(player_detections, reid_embeddings)
        
        # Store track history
        for track in player_tracks:
            bbox = track['bbox']
            center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            self.track_history[track['track_id']].append(center)
        
        # Update ball tracking
        ball_position = None
        if ball_detections is not None and len(ball_detections) > 0:
            # Take highest confidence ball detection
            ball_det = max(ball_detections, key=lambda x: x[4])
            ball_center = [(ball_det[0] + ball_det[2]) / 2, (ball_det[1] + ball_det[3]) / 2]
            
            if self.ball_tracker is None:
                self.ball_tracker = BallTracker(ball_center)
            else:
                self.ball_tracker.update(ball_center)
            
            ball_position = self.ball_tracker.get_position()
        elif self.ball_tracker is not None:
            # Predict ball position
            ball_position = self.ball_tracker.predict()
            
            if self.ball_tracker.is_lost():
                self.ball_tracker = None
                ball_position = None
        
        return {
            'players': player_tracks,
            'ball': {
                'position': ball_position,
                'velocity': self.ball_tracker.get_velocity() if self.ball_tracker else None,
                'tracked': self.ball_tracker is not None
            } if ball_position is not None else None
        }
    
    def get_track_history(self, track_id, max_length=30):
        """Get position history for a track"""
        history = self.track_history[track_id]
        return history[-max_length:] if len(history) > max_length else history
    
    def reset(self):
        """Reset all trackers"""
        self.player_tracker = ByteTracker()
        self.ball_tracker = None
        self.frame_count = 0
        self.track_history.clear()


if __name__ == "__main__":
    # Test tracker
    print("Testing ByteTracker...")
    
    tracker = MultiObjectTracker()
    
    # Simulate detections
    frame1_players = [
        [100, 100, 150, 200, 0.9, 0],  # Player 1
        [300, 150, 350, 250, 0.85, 0], # Player 2
    ]
    frame1_ball = [[200, 180, 210, 190, 0.7]]
    
    result1 = tracker.update(frame1_players, frame1_ball)
    print(f"Frame 1: {len(result1['players'])} players tracked")
    print(f"Ball tracked: {result1['ball'] is not None}")
    
    # Frame 2 (moved slightly)
    frame2_players = [
        [105, 105, 155, 205, 0.88, 0],
        [305, 155, 355, 255, 0.87, 0],
    ]
    frame2_ball = [[205, 185, 215, 195, 0.65]]
    
    result2 = tracker.update(frame2_players, frame2_ball)
    print(f"Frame 2: {len(result2['players'])} players tracked")
    print(f"Track IDs: {[p['track_id'] for p in result2['players']]}")
    
    print("✅ Tracker test complete!")
