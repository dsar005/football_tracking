"""
Tactical Analytics System
Computes Voronoi pitch control, formations, xT values, and pass networks
"""

import numpy as np
from scipy.spatial import Voronoi, ConvexHull
from scipy.spatial.distance import cdist
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
from src.config import config_enhanced as cfg


class VoronoiPitchControl:
    """
    Computes pitch control using Voronoi tessellation
    """
    
    def __init__(self):
        self.grid_resolution = (50, 34)  # Higher resolution for visualization
        
    def compute_control(self, player_positions, teams):
        """
        Compute Voronoi-based pitch control
        
        Args:
            player_positions: List of [x, y] in world coords (meters)
            teams: List of team IDs (0 or 1) for each player
            
        Returns:
            Dict with control_map, team0_control, team1_control
        """
        if len(player_positions) < 4:
            return None
        
        positions = np.array(player_positions)
        teams = np.array(teams)
        
        # Add corner points to bound the Voronoi diagram
        corners = np.array([
            [-10, -10],
            [cfg.PITCH_LENGTH + 10, -10],
            [cfg.PITCH_LENGTH + 10, cfg.PITCH_WIDTH + 10],
            [-10, cfg.PITCH_WIDTH + 10]
        ])
        extended_positions = np.vstack([positions, corners])
        extended_teams = np.concatenate([teams, [-1, -1, -1, -1]])
        
        # Compute Voronoi
        try:
            vor = Voronoi(extended_positions)
        except:
            return None
        
        # Create grid
        x_grid = np.linspace(0, cfg.PITCH_LENGTH, self.grid_resolution[0])
        y_grid = np.linspace(0, cfg.PITCH_WIDTH, self.grid_resolution[1])
        xx, yy = np.meshgrid(x_grid, y_grid)
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        
        # Assign each grid point to nearest player
        distances = cdist(grid_points, positions)
        nearest_player = np.argmin(distances, axis=1)
        
        # Map to teams
        control_map = teams[nearest_player].reshape(self.grid_resolution[1], self.grid_resolution[0])
        
        # Calculate control percentages
        team0_cells = np.sum(control_map == 0)
        team1_cells = np.sum(control_map == 1)
        total_cells = team0_cells + team1_cells
        
        team0_control = team0_cells / total_cells if total_cells > 0 else 0.5
        team1_control = team1_cells / total_cells if total_cells > 0 else 0.5
        
        return {
            'control_map': control_map,
            'team0_control': float(team0_control),
            'team1_control': float(team1_control),
            'grid_x': x_grid,
            'grid_y': y_grid
        }
    
    def compute_player_control_area(self, player_position, all_positions):
        """
        Compute control area for a specific player
        
        Returns:
            Area in square meters
        """
        if len(all_positions) < 4:
            return 0.0
        
        positions = np.array(all_positions)
        
        # Add corners
        corners = np.array([
            [-10, -10],
            [cfg.PITCH_LENGTH + 10, -10],
            [cfg.PITCH_LENGTH + 10, cfg.PITCH_WIDTH + 10],
            [-10, cfg.PITCH_WIDTH + 10]
        ])
        extended_positions = np.vstack([positions, corners])
        
        try:
            vor = Voronoi(extended_positions)
            player_idx = 0  # Assuming player_position is first in all_positions
            
            # Get Voronoi cell vertices
            region_idx = vor.point_region[player_idx]
            vertex_indices = vor.regions[region_idx]
            
            if -1 in vertex_indices or len(vertex_indices) < 3:
                return 0.0
            
            vertices = vor.vertices[vertex_indices]
            
            # Clip to pitch bounds
            vertices[:, 0] = np.clip(vertices[:, 0], 0, cfg.PITCH_LENGTH)
            vertices[:, 1] = np.clip(vertices[:, 1], 0, cfg.PITCH_WIDTH)
            
            # Compute area using shoelace formula
            area = 0.5 * np.abs(np.dot(vertices[:, 0], np.roll(vertices[:, 1], 1)) -
                                 np.dot(vertices[:, 1], np.roll(vertices[:, 0], 1)))
            
            return float(area)
        except:
            return 0.0


class FormationDetector:
    """
    Detects team formation using player positioning
    """
    
    def __init__(self):
        self.common_formations = {
            '4-4-2': [4, 4, 2],
            '4-3-3': [4, 3, 3],
            '4-2-3-1': [4, 2, 3, 1],
            '3-5-2': [3, 5, 2],
            '3-4-3': [3, 4, 3],
            '5-3-2': [5, 3, 2],
            '4-5-1': [4, 5, 1],
        }
        
    def detect(self, player_positions, team_id, attacking_direction='right'):
        """
        Detect formation for a team
        
        Args:
            player_positions: List of [x, y] in world coords
            team_id: 0 or 1
            attacking_direction: 'left' or 'right'
            
        Returns:
            Dict with formation name and player roles
        """
        if len(player_positions) < 7:  # Need at least 7 outfield players
            return {'formation': 'unknown', 'lines': []}
        
        positions = np.array(player_positions)
        
        # Determine x-axis orientation
        if attacking_direction == 'right':
            x_coords = positions[:, 0]
        else:
            x_coords = cfg.PITCH_LENGTH - positions[:, 0]
        
        # Sort by x (defensive to attacking)
        sorted_indices = np.argsort(x_coords)
        sorted_positions = positions[sorted_indices]
        sorted_x = x_coords[sorted_indices]
        
        # Identify goalkeeper (most defensive player)
        gk_idx = 0
        outfield = sorted_positions[1:]
        outfield_x = sorted_x[1:]
        
        # Cluster players into lines using x-coordinate gaps
        lines = self._cluster_into_lines(outfield, outfield_x)
        
        # Match to known formations
        line_counts = [len(line) for line in lines]
        formation_name = self._match_formation(line_counts)
        
        return {
            'formation': formation_name,
            'lines': line_counts,
            'goalkeeper': sorted_positions[gk_idx].tolist(),
            'defenders': [p.tolist() for p in lines[0]] if len(lines) > 0 else [],
            'midfielders': [p.tolist() for p in lines[1]] if len(lines) > 1 else [],
            'forwards': [p.tolist() for p in lines[2]] if len(lines) > 2 else []
        }
    
    def _cluster_into_lines(self, positions, x_coords, max_lines=3):
        """Cluster players into defensive lines"""
        if len(positions) == 0:
            return []
        
        # Use gaps in x-coordinates to identify lines
        sorted_indices = np.argsort(x_coords)
        sorted_x = x_coords[sorted_indices]
        sorted_pos = positions[sorted_indices]
        
        # Find large gaps (line boundaries)
        gaps = np.diff(sorted_x)
        mean_gap = np.mean(gaps)
        
        # Identify line boundaries (gaps > 1.5 * mean)
        line_boundaries = np.where(gaps > mean_gap * 1.5)[0] + 1
        
        # Limit to max_lines
        if len(line_boundaries) > max_lines - 1:
            largest_gaps = np.argsort(gaps)[-max_lines + 1:]
            line_boundaries = np.sort(largest_gaps) + 1
        
        # Split into lines
        lines = []
        start = 0
        for boundary in line_boundaries:
            lines.append(sorted_pos[start:boundary])
            start = boundary
        lines.append(sorted_pos[start:])
        
        return lines
    
    def _match_formation(self, line_counts):
        """Match line counts to known formation"""
        # Convert to string
        if len(line_counts) == 0:
            return 'unknown'
        
        formation_str = '-'.join(map(str, line_counts))
        
        # Check exact match
        if formation_str in self.common_formations:
            return formation_str
        
        # Find closest match
        best_match = 'unknown'
        min_diff = float('inf')
        
        for name, counts in self.common_formations.items():
            if len(counts) != len(line_counts):
                continue
            
            diff = sum(abs(a - b) for a, b in zip(counts, line_counts))
            if diff < min_diff:
                min_diff = diff
                best_match = name
        
        if min_diff <= 2:  # Allow small deviations
            return best_match + ' (approx)'
        
        return formation_str  # Return detected counts if no match


class ExpectedThreat:
    """
    Computes Expected Threat (xT) values for pitch locations
    """
    
    def __init__(self):
        # Pre-computed xT grid from config (12x8)
        self.xt_grid = cfg.XT_GRID
        self.grid_shape = self.xt_grid.shape
        
    def get_xt_value(self, position):
        """
        Get xT value for a position
        
        Args:
            position: [x, y] in world coords (meters)
            
        Returns:
            xT value (0-1)
        """
        x, y = position
        
        # Map to xT grid indices
        col = int((x / cfg.PITCH_LENGTH) * self.grid_shape[1])
        row = int((y / cfg.PITCH_WIDTH) * self.grid_shape[0])
        
        # Clamp to grid bounds
        col = max(0, min(self.grid_shape[1] - 1, col))
        row = max(0, min(self.grid_shape[0] - 1, row))
        
        return float(self.xt_grid[row, col])
    
    def compute_move_xt(self, start_pos, end_pos):
        """
        Compute xT change for a movement (pass, dribble)
        
        Returns:
            xT gain (positive = offensive gain)
        """
        start_xt = self.get_xt_value(start_pos)
        end_xt = self.get_xt_value(end_pos)
        
        return end_xt - start_xt
    
    def get_xt_map(self, resolution=(50, 34)):
        """
        Get full-resolution xT heatmap
        
        Returns:
            2D array of xT values
        """
        x_grid = np.linspace(0, cfg.PITCH_LENGTH, resolution[0])
        y_grid = np.linspace(0, cfg.PITCH_WIDTH, resolution[1])
        
        xt_map = np.zeros((resolution[1], resolution[0]))
        
        for i, y in enumerate(y_grid):
            for j, x in enumerate(x_grid):
                xt_map[i, j] = self.get_xt_value([x, y])
        
        return xt_map


class PassNetwork:
    """
    Builds pass network graph for team analysis
    """
    
    def __init__(self):
        self.passes = defaultdict(lambda: defaultdict(int))  # {passer: {receiver: count}}
        self.player_positions = defaultdict(list)  # Average positions
        
    def add_pass(self, passer_id, receiver_id, start_pos, end_pos):
        """Add a pass to the network"""
        self.passes[passer_id][receiver_id] += 1
        self.player_positions[passer_id].append(start_pos)
        self.player_positions[receiver_id].append(end_pos)
    
    def get_adjacency_matrix(self, player_ids):
        """
        Get adjacency matrix for pass network
        
        Returns:
            NxN matrix where [i,j] = passes from player i to player j
        """
        n = len(player_ids)
        matrix = np.zeros((n, n))
        
        id_to_idx = {pid: i for i, pid in enumerate(player_ids)}
        
        for passer in self.passes:
            if passer not in id_to_idx:
                continue
            i = id_to_idx[passer]
            
            for receiver, count in self.passes[passer].items():
                if receiver not in id_to_idx:
                    continue
                j = id_to_idx[receiver]
                matrix[i, j] = count
        
        return matrix
    
    def compute_centrality(self, player_ids):
        """
        Compute pass centrality metrics
        
        Returns:
            Dict with degree, betweenness for each player
        """
        adj_matrix = self.get_adjacency_matrix(player_ids)
        n = len(player_ids)
        
        centrality = {}
        
        for i, pid in enumerate(player_ids):
            # Degree centrality (total passes involved)
            out_degree = np.sum(adj_matrix[i, :])
            in_degree = np.sum(adj_matrix[:, i])
            degree = out_degree + in_degree
            
            centrality[pid] = {
                'degree': int(degree),
                'out_degree': int(out_degree),
                'in_degree': int(in_degree)
            }
        
        return centrality
    
    def get_average_positions(self):
        """Get average position for each player"""
        avg_positions = {}
        
        for player_id, positions in self.player_positions.items():
            if len(positions) > 0:
                avg_positions[player_id] = np.mean(positions, axis=0).tolist()
        
        return avg_positions
    
    def get_top_connections(self, top_k=10):
        """Get top K most frequent pass connections"""
        connections = []
        
        for passer in self.passes:
            for receiver, count in self.passes[passer].items():
                connections.append({
                    'passer': passer,
                    'receiver': receiver,
                    'count': count
                })
        
        # Sort by count
        connections.sort(key=lambda x: x['count'], reverse=True)
        
        return connections[:top_k]


class TacticalAnalyzer:
    """
    Main tactical analysis system integrating all analytics
    """
    
    def __init__(self):
        self.voronoi = VoronoiPitchControl()
        self.formation_detector = FormationDetector()
        self.xt_calculator = ExpectedThreat()
        self.pass_networks = {0: PassNetwork(), 1: PassNetwork()}
        
    def analyze_frame(self, player_data, ball_position=None):
        """
        Perform tactical analysis on a frame
        
        Args:
            player_data: List of dicts with track_id, position, team
            ball_position: [x, y] or None
            
        Returns:
            Dict with pitch_control, formations, xt_values
        """
        # Separate by team
        team0_players = [p for p in player_data if p.get('team') == 0]
        team1_players = [p for p in player_data if p.get('team') == 1]
        
        # Compute pitch control
        all_positions = [p['position'] for p in player_data]
        all_teams = [p['team'] for p in player_data]
        
        pitch_control = self.voronoi.compute_control(all_positions, all_teams)
        
        # Detect formations
        team0_formation = self.formation_detector.detect(
            [p['position'] for p in team0_players],
            team_id=0,
            attacking_direction='right'
        )
        
        team1_formation = self.formation_detector.detect(
            [p['position'] for p in team1_players],
            team_id=1,
            attacking_direction='left'
        )
        
        # Compute xT for ball position
        ball_xt = None
        if ball_position:
            ball_xt = self.xt_calculator.get_xt_value(ball_position)
        
        return {
            'pitch_control': pitch_control,
            'formations': {
                'team0': team0_formation,
                'team1': team1_formation
            },
            'ball_xt': ball_xt
        }
    
    def process_pass(self, pass_event):
        """Process a pass event for network analysis"""
        team = pass_event.get('passer_team')
        if team is None or team not in [0, 1]:
            return
        
        self.pass_networks[team].add_pass(
            pass_event['passer_id'],
            pass_event['receiver_id'],
            pass_event['start_position'],
            pass_event['end_position']
        )
        
        # Compute xT gain
        xt_gain = self.xt_calculator.compute_move_xt(
            pass_event['start_position'],
            pass_event['end_position']
        )
        pass_event['xt_gain'] = xt_gain
    
    def get_match_summary(self):
        """Get summary statistics for the match"""
        summary = {}
        
        for team_id in [0, 1]:
            network = self.pass_networks[team_id]
            player_ids = list(network.player_positions.keys())
            
            centrality = network.compute_centrality(player_ids)
            avg_positions = network.get_average_positions()
            top_connections = network.get_top_connections(top_k=5)
            
            summary[f'team{team_id}'] = {
                'pass_network_centrality': centrality,
                'average_positions': avg_positions,
                'top_pass_connections': top_connections
            }
        
        return summary


if __name__ == "__main__":
    # Test tactical analytics
    print("Testing TacticalAnalyzer...")
    
    analyzer = TacticalAnalyzer()
    
    # Simulate player data
    player_data = [
        {'track_id': 1, 'position': [20, 30], 'team': 0},
        {'track_id': 2, 'position': [30, 20], 'team': 0},
        {'track_id': 3, 'position': [30, 40], 'team': 0},
        {'track_id': 4, 'position': [50, 34], 'team': 0},
        {'track_id': 5, 'position': [85, 30], 'team': 1},
        {'track_id': 6, 'position': [75, 20], 'team': 1},
        {'track_id': 7, 'position': [75, 40], 'team': 1},
        {'track_id': 8, 'position': [55, 34], 'team': 1},
    ]
    
    # Analyze frame
    result = analyzer.analyze_frame(player_data, ball_position=[40, 34])
    
    print(f"Pitch control - Team 0: {result['pitch_control']['team0_control']:.2%}")
    print(f"Pitch control - Team 1: {result['pitch_control']['team1_control']:.2%}")
    print(f"Team 0 formation: {result['formations']['team0']['formation']}")
    print(f"Team 1 formation: {result['formations']['team1']['formation']}")
    print(f"Ball xT value: {result['ball_xt']:.4f}")
    
    # Test pass network
    pass_event = {
        'passer_id': 1,
        'receiver_id': 2,
        'passer_team': 0,
        'start_position': [20, 30],
        'end_position': [30, 20]
    }
    analyzer.process_pass(pass_event)
    print(f"Pass xT gain: {pass_event['xt_gain']:.4f}")
    
    print("✅ Tactical analytics test complete!")
