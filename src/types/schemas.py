"""
JSON Output Schemas and Formatters
Implements 5 output formats: frame_data, event_data, player_stats, match_summary, pass_network
"""

import json
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional
from collections import defaultdict
from src.config import config_enhanced as cfg


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class FrameDataSchema:
    """
    Schema 1: Per-frame tracking data
    Contains all player and ball positions with metadata
    """
    
    @staticmethod
    def format(frame_id, timestamp, players, ball, pitch_control=None, formations=None):
        """
        Format frame data
        
        Args:
            frame_id: Frame number
            timestamp: Time in seconds or frame index
            players: List of player dicts with track_id, bbox, position, grid, team, velocity
            ball: Dict with position, grid, velocity or None
            pitch_control: Optional pitch control data
            formations: Optional formation data
            
        Returns:
            Dict with frame data
        """
        frame = {
            'frame_id': int(frame_id),
            'timestamp': float(timestamp),
            'players': [],
            'ball': None,
            'pitch_control': pitch_control,
            'formations': formations
        }
        
        # Format players
        for player in players:
            player_data = {
                'track_id': int(player['track_id']),
                'team': int(player.get('team', -1)),
                'bbox': {
                    'x1': float(player['bbox'][0]),
                    'y1': float(player['bbox'][1]),
                    'x2': float(player['bbox'][2]),
                    'y2': float(player['bbox'][3])
                },
                'position_world': {
                    'x': float(player['position'][0]),
                    'y': float(player['position'][1])
                } if player.get('position') else None,
                'position_grid': {
                    'row': int(player['grid'][0]),
                    'col': int(player['grid'][1])
                } if player.get('grid') else None,
                'velocity': {
                    'vx': float(player['velocity'][0]),
                    'vy': float(player['velocity'][1])
                } if player.get('velocity') is not None and len(player['velocity']) >= 2 else None,
                'confidence': float(player.get('confidence', 0.0))
            }
            frame['players'].append(player_data)
        
        # Format ball
        if ball:
            frame['ball'] = {
                'position_world': {
                    'x': float(ball['position'][0]),
                    'y': float(ball['position'][1])
                } if ball.get('position') is not None else None,
                'position_grid': {
                    'row': int(ball['grid'][0]),
                    'col': int(ball['grid'][1])
                } if ball.get('grid') else None,
                'velocity': {
                    'vx': float(ball['velocity'][0]),
                    'vy': float(ball['velocity'][1])
                } if ball.get('velocity') is not None and len(ball['velocity']) >= 2 else None,
                'tracked': bool(ball.get('tracked', False))
            }
        
        return frame
    
    @staticmethod
    def validate(frame_data):
        """Validate frame data schema"""
        required = ['frame_id', 'timestamp', 'players', 'ball']
        return all(k in frame_data for k in required)


class EventDataSchema:
    """
    Schema 2: Event data (passes, shots, goals, assists)
    """
    
    @staticmethod
    def format_pass(pass_event):
        """Format pass event"""
        return {
            'event_type': 'pass',
            'event_id': f"pass_{pass_event['start_frame']}_{pass_event['passer_id']}",
            'frame_start': int(pass_event['start_frame']),
            'frame_end': int(pass_event['end_frame']),
            'duration_frames': int(pass_event['duration']),
            'passer': {
                'player_id': int(pass_event['passer_id']),
                'team': int(pass_event['passer_team']),
                'position': {
                    'x': float(pass_event['start_position'][0]),
                    'y': float(pass_event['start_position'][1])
                }
            },
            'receiver': {
                'player_id': int(pass_event['receiver_id']),
                'team': int(pass_event['receiver_team']),
                'position': {
                    'x': float(pass_event['end_position'][0]),
                    'y': float(pass_event['end_position'][1])
                }
            },
            'distance_meters': float(pass_event['distance']),
            'successful': bool(pass_event['successful']),
            'xt_gain': float(pass_event.get('xt_gain', 0.0))
        }
    
    @staticmethod
    def format_shot(shot_event):
        """Format shot event"""
        return {
            'event_type': 'shot',
            'event_id': f"shot_{shot_event['frame']}_{shot_event.get('shooter_id', 'unknown')}",
            'frame': int(shot_event['frame']),
            'shooter': {
                'player_id': int(shot_event['shooter_id']) if shot_event.get('shooter_id') else None,
                'team': int(shot_event['team']) if shot_event.get('team') is not None else None
            },
            'position': {
                'x': float(shot_event['position'][0]),
                'y': float(shot_event['position'][1])
            },
            'velocity_ms': float(shot_event['velocity']),
            'distance_to_goal_meters': float(shot_event['distance_to_goal']),
            'angle_degrees': float(shot_event['angle_to_goal']),
            'target_goal': str(shot_event['target_goal'])
        }
    
    @staticmethod
    def format_goal(goal_event):
        """Format goal event"""
        return {
            'event_type': 'goal',
            'event_id': f"goal_{goal_event['frame']}",
            'frame': int(goal_event['frame']),
            'scoring_team': int(goal_event['scoring_team']),
            'goal_side': str(goal_event['goal_side']),
            'position': {
                'x': float(goal_event['position'][0]),
                'y': float(goal_event['position'][1])
            }
        }
    
    @staticmethod
    def format_assist(assist_event):
        """Format assist event"""
        return {
            'event_type': 'assist',
            'event_id': f"assist_{assist_event['frame']}_{assist_event['assister_id']}",
            'frame': int(assist_event['frame']),
            'assister': {
                'player_id': int(assist_event['assister_id']),
                'team': int(assist_event['team'])
            },
            'goal_scorer': {
                'player_id': int(assist_event['goal_scorer_id'])
            },
            'pass_distance_meters': float(assist_event['pass_distance']),
            'time_to_goal_frames': int(assist_event['time_to_goal'])
        }
    
    @staticmethod
    def format_events(events):
        """Format list of all events"""
        formatted = []
        
        for event in events:
            event_type = event.get('type')
            
            if event_type == 'pass' or event_type == 'interception':
                formatted.append(EventDataSchema.format_pass(event))
            elif event_type == 'shot':
                formatted.append(EventDataSchema.format_shot(event))
            elif event_type == 'goal':
                formatted.append(EventDataSchema.format_goal(event))
            elif event_type == 'assist':
                formatted.append(EventDataSchema.format_assist(event))
        
        return formatted


class PlayerStatsSchema:
    """
    Schema 3: Aggregated player statistics
    """
    
    @staticmethod
    def compute_stats(player_id, frame_data, events):
        """
        Compute statistics for a player
        
        Args:
            player_id: Track ID
            frame_data: List of all frame dicts
            events: List of all events
            
        Returns:
            Dict with player statistics
        """
        # Gather player appearances
        appearances = []
        positions = []
        velocities = []
        
        for frame in frame_data:
            for player in frame['players']:
                if player['track_id'] == player_id:
                    appearances.append(frame['frame_id'])
                    if player['position_world']:
                        positions.append([
                            player['position_world']['x'],
                            player['position_world']['y']
                        ])
                    if player['velocity']:
                        velocities.append([
                            player['velocity']['vx'],
                            player['velocity']['vy']
                        ])
        
        # Compute statistics
        stats = {
            'player_id': int(player_id),
            'appearances': len(appearances),
            'first_frame': int(min(appearances)) if appearances else 0,
            'last_frame': int(max(appearances)) if appearances else 0
        }
        
        # Average position
        if positions:
            avg_pos = np.mean(positions, axis=0)
            stats['average_position'] = {
                'x': float(avg_pos[0]),
                'y': float(avg_pos[1])
            }
        else:
            stats['average_position'] = None
        
        # Distance covered
        if len(positions) > 1:
            distances = [np.linalg.norm(np.array(positions[i+1]) - np.array(positions[i])) 
                        for i in range(len(positions) - 1)]
            stats['distance_covered_meters'] = float(sum(distances))
        else:
            stats['distance_covered_meters'] = 0.0
        
        # Average speed
        if velocities:
            speeds = [np.linalg.norm(v) for v in velocities]
            stats['average_speed_ms'] = float(np.mean(speeds))
            stats['max_speed_ms'] = float(np.max(speeds))
        else:
            stats['average_speed_ms'] = 0.0
            stats['max_speed_ms'] = 0.0
        
        # Event counts
        stats['passes_made'] = len([e for e in events 
                                     if e.get('type') in ['pass', 'interception'] 
                                     and e.get('passer_id') == player_id])
        stats['passes_received'] = len([e for e in events 
                                        if e.get('type') == 'pass' 
                                        and e.get('receiver_id') == player_id])
        stats['shots'] = len([e for e in events 
                             if e.get('type') == 'shot' 
                             and e.get('shooter_id') == player_id])
        stats['assists'] = len([e for e in events 
                               if e.get('type') == 'assist' 
                               and e.get('assister_id') == player_id])
        
        return stats


class MatchSummarySchema:
    """
    Schema 4: High-level match summary
    """
    
    @staticmethod
    def compute_summary(frame_data, events, metadata=None):
        """
        Compute match summary
        
        Returns:
            Dict with match-level statistics
        """
        summary = {
            'metadata': metadata or {},
            'frames': {
                'total': len(frame_data),
                'first': int(frame_data[0]['frame_id']) if frame_data else 0,
                'last': int(frame_data[-1]['frame_id']) if frame_data else 0
            },
            'events': {
                'total': len(events),
                'passes': len([e for e in events if e.get('type') == 'pass']),
                'interceptions': len([e for e in events if e.get('type') == 'interception']),
                'shots': len([e for e in events if e.get('type') == 'shot']),
                'goals': len([e for e in events if e.get('type') == 'goal']),
                'assists': len([e for e in events if e.get('type') == 'assist'])
            },
            'teams': {}
        }
        
        # Team statistics
        for team_id in [0, 1]:
            team_events = {
                'passes': [e for e in events if e.get('type') == 'pass' and e.get('passer_team') == team_id],
                'shots': [e for e in events if e.get('type') == 'shot' and e.get('team') == team_id],
                'goals': [e for e in events if e.get('type') == 'goal' and e.get('scoring_team') == team_id]
            }
            
            # Pass accuracy
            successful_passes = [p for p in team_events['passes'] if p.get('successful', False)]
            pass_accuracy = (len(successful_passes) / len(team_events['passes'])) if team_events['passes'] else 0.0
            
            summary['teams'][f'team_{team_id}'] = {
                'passes': len(team_events['passes']),
                'pass_accuracy': float(pass_accuracy),
                'shots': len(team_events['shots']),
                'goals': len(team_events['goals']),
                'possession_pct': 0.0  # Computed separately if available
            }
        
        return summary


class PassNetworkSchema:
    """
    Schema 5: Team pass networks
    """
    
    @staticmethod
    def format_network(pass_network, team_id):
        """
        Format pass network data
        
        Args:
            pass_network: PassNetwork object
            team_id: Team identifier
            
        Returns:
            Dict with network data
        """
        player_ids = list(pass_network.player_positions.keys())
        
        # Get adjacency matrix
        adj_matrix = pass_network.get_adjacency_matrix(player_ids)
        
        # Get centrality metrics
        centrality = pass_network.compute_centrality(player_ids)
        
        # Get average positions
        avg_positions = pass_network.get_average_positions()
        
        # Get top connections
        top_connections = pass_network.get_top_connections(top_k=10)
        
        # Format nodes
        nodes = []
        for i, player_id in enumerate(player_ids):
            node = {
                'player_id': int(player_id),
                'degree': int(centrality[player_id]['degree']),
                'passes_made': int(centrality[player_id]['out_degree']),
                'passes_received': int(centrality[player_id]['in_degree']),
                'average_position': {
                    'x': float(avg_positions[player_id][0]),
                    'y': float(avg_positions[player_id][1])
                } if player_id in avg_positions else None
            }
            nodes.append(node)
        
        # Format edges
        edges = []
        for conn in top_connections:
            edge = {
                'source': int(conn['passer']),
                'target': int(conn['receiver']),
                'weight': int(conn['count'])
            }
            edges.append(edge)
        
        return {
            'team_id': int(team_id),
            'nodes': nodes,
            'edges': edges,
            'total_passes': int(np.sum(adj_matrix))
        }


class SchemaExporter:
    """
    Main exporter class for all schemas
    """
    
    def __init__(self, output_dir='results'):
        self.output_dir = output_dir
        # Create directory if it doesn't exist
        import os
        os.makedirs(self.output_dir, exist_ok=True)
        
    def export_frame_data(self, frame_data_list, filename='frame_data.json'):
        """Export all frame data"""
        output = {
            'schema_version': '1.0',
            'data_type': 'frame_data',
            'generated_at': datetime.now().isoformat(),
            'total_frames': len(frame_data_list),
            'frames': frame_data_list
        }
        
        filepath = f"{self.output_dir}/{filename}"
        with open(filepath, 'w') as f:
            json.dump(output, f, cls=NumpyEncoder, indent=2)
        
        print(f"✅ Exported {len(frame_data_list)} frames to {filepath}")
        return filepath
    
    def export_event_data(self, events, filename='event_data.json'):
        """Export all events"""
        formatted_events = EventDataSchema.format_events(events)
        
        output = {
            'schema_version': '1.0',
            'data_type': 'event_data',
            'generated_at': datetime.now().isoformat(),
            'total_events': len(formatted_events),
            'events': formatted_events
        }
        
        filepath = f"{self.output_dir}/{filename}"
        with open(filepath, 'w') as f:
            json.dump(output, f, cls=NumpyEncoder, indent=2)
        
        print(f"✅ Exported {len(formatted_events)} events to {filepath}")
        return filepath
    
    def export_player_stats(self, player_stats, filename='player_stats.json'):
        """Export player statistics"""
        output = {
            'schema_version': '1.0',
            'data_type': 'player_stats',
            'generated_at': datetime.now().isoformat(),
            'total_players': len(player_stats),
            'players': player_stats
        }
        
        filepath = f"{self.output_dir}/{filename}"
        with open(filepath, 'w') as f:
            json.dump(output, f, cls=NumpyEncoder, indent=2)
        
        print(f"✅ Exported stats for {len(player_stats)} players to {filepath}")
        return filepath
    
    def export_match_summary(self, summary, filename='match_summary.json'):
        """Export match summary"""
        output = {
            'schema_version': '1.0',
            'data_type': 'match_summary',
            'generated_at': datetime.now().isoformat(),
            'summary': summary
        }
        
        filepath = f"{self.output_dir}/{filename}"
        with open(filepath, 'w') as f:
            json.dump(output, f, cls=NumpyEncoder, indent=2)
        
        print(f"✅ Exported match summary to {filepath}")
        return filepath
    
    def export_pass_networks(self, networks, filename='pass_networks.json'):
        """Export pass networks for both teams"""
        output = {
            'schema_version': '1.0',
            'data_type': 'pass_networks',
            'generated_at': datetime.now().isoformat(),
            'networks': networks
        }
        
        filepath = f"{self.output_dir}/{filename}"
        with open(filepath, 'w') as f:
            json.dump(output, f, cls=NumpyEncoder, indent=2)
        
        print(f"✅ Exported pass networks to {filepath}")
        return filepath


if __name__ == "__main__":
    # Test schemas
    print("Testing JSON Schemas...")
    
    # Test frame data
    frame = FrameDataSchema.format(
        frame_id=1,
        timestamp=0.0,
        players=[{
            'track_id': 1,
            'team': 0,
            'bbox': [100, 100, 150, 200],
            'position': [20.5, 34.0],
            'grid': [5, 3],
            'velocity': [1.5, 0.2],
            'confidence': 0.95
        }],
        ball={'position': [21, 34], 'grid': [5, 3], 'velocity': [0.1, 0.0], 'tracked': True}
    )
    print(f"Frame data valid: {FrameDataSchema.validate(frame)}")
    
    # Test event data
    pass_event = {
        'type': 'pass',
        'start_frame': 10,
        'end_frame': 20,
        'duration': 10,
        'passer_id': 1,
        'receiver_id': 2,
        'passer_team': 0,
        'receiver_team': 0,
        'start_position': [20, 30],
        'end_position': [40, 35],
        'distance': 20.6,
        'successful': True,
        'xt_gain': 0.05
    }
    formatted_pass = EventDataSchema.format_pass(pass_event)
    print(f"Pass event formatted: event_id={formatted_pass['event_id']}")
    
    # Test exporter
    exporter = SchemaExporter()
    print(f"Exporter ready with output dir: {exporter.output_dir}")
    
    print("✅ Schema tests complete!")
