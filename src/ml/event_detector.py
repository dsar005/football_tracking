"""
Event Detection System for Football Match Analysis
Detects passes, shots, goals, and assists using rule-based logic
"""

import numpy as np
from collections import deque, defaultdict
from typing import List, Dict, Optional, Tuple
from src.config import config_enhanced as cfg


class PossessionTracker:
    """
    Tracks ball possession using proximity and temporal stability
    """
    
    def __init__(self, threshold=cfg.POSSESSION_THRESHOLD, stability_frames=cfg.POSSESSION_STABILITY_FRAMES):
        self.threshold = threshold  # meters
        self.stability_frames = stability_frames
        self.current_possessor = None
        self.possession_history = deque(maxlen=stability_frames)
        self.possession_start_frame = None
        
    def update(self, ball_position, player_positions, frame_id):
        """
        Update possession based on ball-player proximity
        
        Args:
            ball_position: [x, y] in world coordinates (meters)
            player_positions: List of dicts with 'track_id', 'position', 'team'
            frame_id: Current frame number
            
        Returns:
            Dict with possessor info or None
        """
        if ball_position is None or len(player_positions) == 0:
            self.possession_history.append(None)
            return None
        
        # Find closest player
        min_dist = float('inf')
        closest_player = None
        
        for player in player_positions:
            pos = player['position']
            dist = np.linalg.norm(np.array(ball_position) - np.array(pos))
            
            if dist < min_dist:
                min_dist = dist
                closest_player = player
        
        # Check if within possession threshold
        if min_dist < self.threshold:
            candidate = closest_player['track_id']
        else:
            candidate = None
        
        self.possession_history.append(candidate)
        
        # Determine stable possession (majority vote over recent frames)
        if len(self.possession_history) >= self.stability_frames:
            counts = {}
            for p_id in self.possession_history:
                if p_id is not None:
                    counts[p_id] = counts.get(p_id, 0) + 1
            
            if counts:
                stable_possessor = max(counts, key=counts.get)
                
                # Check if changed
                if stable_possessor != self.current_possessor:
                    self.current_possessor = stable_possessor
                    self.possession_start_frame = frame_id
                
                # Get possessor info
                for player in player_positions:
                    if player['track_id'] == self.current_possessor:
                        return {
                            'player_id': self.current_possessor,
                            'team': player.get('team', -1),
                            'distance_to_ball': min_dist,
                            'start_frame': self.possession_start_frame
                        }
        
        return None
    
    def get_possession_duration(self, current_frame):
        """Get frames since possession started"""
        if self.possession_start_frame is None:
            return 0
        return current_frame - self.possession_start_frame


class PassDetector:
    """
    Detects passes using trajectory analysis and possession changes
    """
    
    def __init__(self):
        self.ball_trajectory = deque(maxlen=cfg.PASS_TRAJECTORY_FRAMES)
        self.potential_passes = []
        self.confirmed_passes = []
        
    def update(self, ball_position, ball_velocity, possession_info, frame_id):
        """
        Check for pass events
        
        Args:
            ball_position: [x, y] world coords
            ball_velocity: [vx, vy] m/s
            possession_info: Current and previous possession
            frame_id: Current frame
        """
        self.ball_trajectory.append({
            'position': ball_position,
            'velocity': ball_velocity,
            'frame': frame_id
        })
        
        # Detect potential pass start
        if ball_velocity is not None:
            speed = np.linalg.norm(ball_velocity)
            
            if speed > cfg.PASS_MIN_VELOCITY:
                # Ball moving fast enough to be a pass
                if len(self.ball_trajectory) >= 2:
                    prev_speed = np.linalg.norm(self.ball_trajectory[-2]['velocity'])
                    
                    # Check for acceleration (kick event)
                    if speed > prev_speed * 1.5:
                        # Potential pass started
                        self.potential_passes.append({
                            'start_frame': frame_id,
                            'start_position': ball_position.copy(),
                            'passer': possession_info['player_id'] if possession_info else None,
                            'passer_team': possession_info['team'] if possession_info else None,
                            'trajectory': [ball_position.copy()]
                        })
    
    def check_pass_completion(self, possession_info, frame_id):
        """
        Check if any potential passes are complete
        
        Returns:
            List of completed pass events
        """
        completed = []
        
        for i, potential in enumerate(self.potential_passes):
            if potential['passer'] is None:
                continue
            
            # Check if possession changed to different player (same team)
            if possession_info and possession_info['player_id'] != potential['passer']:
                # Calculate pass distance
                start_pos = np.array(potential['start_position'])
                end_pos = np.array(self.ball_trajectory[-1]['position'])
                distance = np.linalg.norm(end_pos - start_pos)
                
                # Validate pass
                if (distance >= cfg.PASS_MIN_DISTANCE and 
                    distance <= cfg.PASS_MAX_DISTANCE and
                    frame_id - potential['start_frame'] <= cfg.PASS_MAX_DURATION):
                    
                    # Check if same team (successful pass) or different team (interception)
                    same_team = (potential['passer_team'] == possession_info['team'])
                    
                    pass_event = {
                        'type': 'pass' if same_team else 'interception',
                        'start_frame': potential['start_frame'],
                        'end_frame': frame_id,
                        'passer_id': potential['passer'],
                        'receiver_id': possession_info['player_id'],
                        'passer_team': potential['passer_team'],
                        'receiver_team': possession_info['team'],
                        'start_position': potential['start_position'],
                        'end_position': end_pos.tolist(),
                        'distance': float(distance),
                        'duration': frame_id - potential['start_frame'],
                        'successful': same_team
                    }
                    
                    completed.append(pass_event)
                    self.confirmed_passes.append(pass_event)
        
        # Remove processed passes
        self.potential_passes = [p for p in self.potential_passes 
                                  if frame_id - p['start_frame'] < cfg.PASS_MAX_DURATION]
        
        return completed


class ShotDetector:
    """
    Detects shot attempts using velocity, angle, and proximity to goal
    """
    
    def __init__(self):
        self.shots = []
        self.last_shot_frame = -100
        
    def update(self, ball_position, ball_velocity, possession_info, frame_id):
        """
        Check for shot events
        
        Returns:
            Shot event dict or None
        """
        if ball_velocity is None or ball_position is None:
            return None
        
        # Avoid duplicate detection
        if frame_id - self.last_shot_frame < cfg.SHOT_MIN_INTERVAL:
            return None
        
        speed = np.linalg.norm(ball_velocity)
        
        # Check velocity threshold
        if speed < cfg.SHOT_MIN_VELOCITY:
            return None
        
        # Check proximity to goal
        left_goal = np.array([0, cfg.PITCH_WIDTH / 2])
        right_goal = np.array([cfg.PITCH_LENGTH, cfg.PITCH_WIDTH / 2])
        
        dist_left = np.linalg.norm(np.array(ball_position) - left_goal)
        dist_right = np.linalg.norm(np.array(ball_position) - right_goal)
        
        # Determine target goal
        if dist_left < dist_right:
            target_goal = left_goal
            goal_side = 'left'
            dist_to_goal = dist_left
        else:
            target_goal = right_goal
            goal_side = 'right'
            dist_to_goal = dist_right
        
        # Check distance constraint
        if dist_to_goal > cfg.SHOT_MAX_DISTANCE:
            return None
        
        # Check angle toward goal
        ball_to_goal = target_goal - np.array(ball_position)
        ball_to_goal_norm = ball_to_goal / (np.linalg.norm(ball_to_goal) + 1e-6)
        velocity_norm = ball_velocity / (speed + 1e-6)
        
        # Dot product gives cosine of angle
        cos_angle = np.dot(ball_to_goal_norm, velocity_norm)
        angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
        
        # Check if shot is toward goal
        if angle > cfg.SHOT_MAX_ANGLE:
            return None
        
        # Valid shot detected
        shot_event = {
            'type': 'shot',
            'frame': frame_id,
            'shooter_id': possession_info['player_id'] if possession_info else None,
            'team': possession_info['team'] if possession_info else None,
            'position': ball_position.copy() if isinstance(ball_position, np.ndarray) else ball_position,
            'velocity': speed,
            'distance_to_goal': float(dist_to_goal),
            'angle_to_goal': float(angle),
            'target_goal': goal_side
        }
        
        self.shots.append(shot_event)
        self.last_shot_frame = frame_id
        
        return shot_event


class GoalDetector:
    """
    Detects goals using goal-line crossing with trajectory interpolation
    """
    
    def __init__(self):
        self.goals = []
        self.ball_history = deque(maxlen=10)
        
    def update(self, ball_position, frame_id):
        """
        Check for goal-line crossing
        
        Returns:
            Goal event dict or None
        """
        if ball_position is None:
            return None
        
        self.ball_history.append({
            'position': np.array(ball_position) if not isinstance(ball_position, np.ndarray) else ball_position,
            'frame': frame_id
        })
        
        if len(self.ball_history) < 2:
            return None
        
        prev = self.ball_history[-2]
        curr = self.ball_history[-1]
        
        # Check left goal (x = 0)
        if self._check_goal_crossing(prev['position'], curr['position'], goal_side='left'):
            goal_event = {
                'type': 'goal',
                'frame': frame_id,
                'goal_side': 'left',
                'scoring_team': 1,  # Team attacking left goal
                'position': curr['position'].tolist()
            }
            self.goals.append(goal_event)
            return goal_event
        
        # Check right goal (x = PITCH_LENGTH)
        if self._check_goal_crossing(prev['position'], curr['position'], goal_side='right'):
            goal_event = {
                'type': 'goal',
                'frame': frame_id,
                'goal_side': 'right',
                'scoring_team': 0,  # Team attacking right goal
                'position': curr['position'].tolist()
            }
            self.goals.append(goal_event)
            return goal_event
        
        return None
    
    def _check_goal_crossing(self, prev_pos, curr_pos, goal_side='left'):
        """
        Check if ball crossed goal line between prev and curr positions
        """
        if goal_side == 'left':
            goal_x = 0
            crossed = prev_pos[0] > goal_x and curr_pos[0] <= goal_x
        else:
            goal_x = cfg.PITCH_LENGTH
            crossed = prev_pos[0] < goal_x and curr_pos[0] >= goal_x
        
        if not crossed:
            return False
        
        # Interpolate y position at goal line
        if abs(curr_pos[0] - prev_pos[0]) < 1e-6:
            y_at_goal = curr_pos[1]
        else:
            t = (goal_x - prev_pos[0]) / (curr_pos[0] - prev_pos[0])
            y_at_goal = prev_pos[1] + t * (curr_pos[1] - prev_pos[1])
        
        # Check if within goal posts
        goal_min_y = cfg.PITCH_WIDTH / 2 - cfg.GOAL_WIDTH / 2
        goal_max_y = cfg.PITCH_WIDTH / 2 + cfg.GOAL_WIDTH / 2
        
        return goal_min_y <= y_at_goal <= goal_max_y


class AssistDetector:
    """
    Detects assists (pass before goal within time window)
    """
    
    def __init__(self, time_window=cfg.ASSIST_TIME_WINDOW):
        self.time_window = time_window  # frames
        self.assists = []
        
    def check_assist(self, goal_event, recent_passes):
        """
        Check if goal has an assist
        
        Args:
            goal_event: Goal event dict
            recent_passes: List of recent pass events
            
        Returns:
            Assist event dict or None
        """
        goal_frame = goal_event['frame']
        goal_team = goal_event['scoring_team']
        
        # Find last pass by scoring team before goal
        valid_passes = [p for p in recent_passes 
                       if p['passer_team'] == goal_team 
                       and p['successful']
                       and goal_frame - p['end_frame'] <= self.time_window
                       and goal_frame - p['end_frame'] >= 0]
        
        if not valid_passes:
            return None
        
        # Get most recent pass
        last_pass = max(valid_passes, key=lambda x: x['end_frame'])
        
        assist_event = {
            'type': 'assist',
            'frame': last_pass['end_frame'],
            'assister_id': last_pass['passer_id'],
            'goal_scorer_id': last_pass['receiver_id'],
            'team': goal_team,
            'pass_distance': last_pass['distance'],
            'time_to_goal': goal_frame - last_pass['end_frame']
        }
        
        self.assists.append(assist_event)
        return assist_event


class EventDetector:
    """
    Main event detection system integrating all detectors
    """
    
    def __init__(self):
        self.possession_tracker = PossessionTracker()
        self.pass_detector = PassDetector()
        self.shot_detector = ShotDetector()
        self.goal_detector = GoalDetector()
        self.assist_detector = AssistDetector()
        
        self.current_possession = None
        self.previous_possession = None
        self.all_events = []
        self.recent_passes = deque(maxlen=100)
        
    def update(self, ball_position, ball_velocity, player_positions, frame_id):
        """
        Process frame and detect all events
        
        Args:
            ball_position: [x, y] world coords (meters)
            ball_velocity: [vx, vy] m/s
            player_positions: List of dicts with track_id, position, team
            frame_id: Current frame number
            
        Returns:
            List of events detected in this frame
        """
        events = []
        
        # Update possession
        self.previous_possession = self.current_possession
        self.current_possession = self.possession_tracker.update(
            ball_position, player_positions, frame_id
        )
        
        # Detect passes
        self.pass_detector.update(ball_position, ball_velocity, self.current_possession, frame_id)
        
        if self.current_possession and self.previous_possession:
            if self.current_possession['player_id'] != self.previous_possession['player_id']:
                completed_passes = self.pass_detector.check_pass_completion(self.current_possession, frame_id)
                events.extend(completed_passes)
                self.recent_passes.extend(completed_passes)
        
        # Detect shots
        shot = self.shot_detector.update(ball_position, ball_velocity, self.current_possession, frame_id)
        if shot:
            events.append(shot)
        
        # Detect goals
        goal = self.goal_detector.update(ball_position, frame_id)
        if goal:
            events.append(goal)
            
            # Check for assist
            assist = self.assist_detector.check_assist(goal, list(self.recent_passes))
            if assist:
                events.append(assist)
        
        # Store all events
        self.all_events.extend(events)
        
        return events
    
    def get_all_events(self):
        """Get all detected events"""
        return self.all_events
    
    def get_events_by_type(self, event_type):
        """Get events of specific type"""
        return [e for e in self.all_events if e['type'] == event_type]
    
    def get_possession_stats(self):
        """Get possession statistics"""
        return {
            'current': self.current_possession,
            'previous': self.previous_possession
        }
    
    def reset(self):
        """Reset all detectors"""
        self.possession_tracker = PossessionTracker()
        self.pass_detector = PassDetector()
        self.shot_detector = ShotDetector()
        self.goal_detector = GoalDetector()
        self.assist_detector = AssistDetector()
        self.all_events.clear()
        self.recent_passes.clear()


if __name__ == "__main__":
    # Test event detection
    print("Testing EventDetector...")
    
    detector = EventDetector()
    
    # Simulate a pass sequence
    player_positions = [
        {'track_id': 1, 'position': [20, 34], 'team': 0},
        {'track_id': 2, 'position': [40, 30], 'team': 0},
    ]
    
    # Frame 1: Player 1 has ball
    events = detector.update(
        ball_position=[20.5, 34],
        ball_velocity=[0, 0],
        player_positions=player_positions,
        frame_id=1
    )
    print(f"Frame 1: {len(events)} events")
    
    # Frame 10: Ball moving fast (pass started)
    events = detector.update(
        ball_position=[25, 33],
        ball_velocity=[8, -1],
        player_positions=player_positions,
        frame_id=10
    )
    print(f"Frame 10: {len(events)} events")
    
    # Frame 20: Player 2 receives ball
    player_positions[0]['position'] = [21, 34]
    player_positions[1]['position'] = [39.5, 30]
    
    events = detector.update(
        ball_position=[39.8, 30],
        ball_velocity=[0.5, 0],
        player_positions=player_positions,
        frame_id=20
    )
    print(f"Frame 20: {len(events)} events - {[e['type'] for e in events]}")
    
    # Get all events
    all_events = detector.get_all_events()
    print(f"\nTotal events detected: {len(all_events)}")
    for event in all_events:
        print(f"  - {event['type']}: frame {event.get('frame', event.get('end_frame', 'N/A'))}")
    
    print("✅ Event detection test complete!")
