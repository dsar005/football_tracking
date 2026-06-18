"""
Quick Data Query Utility
Easily find player stats, goals, assists, and Player of the Match from your tracking results
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional


class MatchDataReader:
    """Read and query football match data from JSON files"""
    
    def __init__(self, data_dir='results/data'):
        """Initialize with path to data directory"""
        self.data_dir = Path(data_dir)
        self._load_data()
    
    def _load_data(self):
        """Load all JSON data files"""
        self.player_stats = self._load_json('player_stats.json')
        self.event_data = self._load_json('event_data.json')
        self.match_summary = self._load_json('match_summary.json')
        self.pass_networks = self._load_json('pass_networks.json')
        self.frame_data = self._load_json('frame_data.json')
    
    def _load_json(self, filename):
        """Load a JSON file"""
        filepath = self.data_dir / filename
        if not filepath.exists():
            print(f"⚠️ File not found: {filepath}")
            return None
        
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def get_player_stats(self, player_id: Optional[int] = None) -> List[Dict]:
        """Get stats for a specific player or all players"""
        if not self.player_stats:
            return []
        
        players = self.player_stats.get('players', [])
        
        if player_id is not None:
            return [p for p in players if p['player_id'] == player_id]
        
        return players
    
    def get_top_assisters(self, top_n: int = 5) -> List[Dict]:
        """Get players with most assists"""
        players = self.get_player_stats()
        sorted_players = sorted(players, key=lambda p: p.get('assists', 0), reverse=True)
        return sorted_players[:top_n]
    
    def get_top_passers(self, top_n: int = 5) -> List[Dict]:
        """Get players who made most passes"""
        players = self.get_player_stats()
        sorted_players = sorted(players, key=lambda p: p.get('passes_made', 0), reverse=True)
        return sorted_players[:top_n]
    
    def get_most_distance_covered(self, top_n: int = 5) -> List[Dict]:
        """Get players who covered most distance"""
        players = self.get_player_stats()
        sorted_players = sorted(players, key=lambda p: p.get('distance_covered_meters', 0), reverse=True)
        return sorted_players[:top_n]
    
    def get_fastest_players(self, top_n: int = 5) -> List[Dict]:
        """Get players with highest max speed"""
        players = self.get_player_stats()
        sorted_players = sorted(players, key=lambda p: p.get('max_speed_ms', 0), reverse=True)
        return sorted_players[:top_n]
    
    def get_top_shooters(self, top_n: int = 5) -> List[Dict]:
        """Get players with most shots"""
        players = self.get_player_stats()
        sorted_players = sorted(players, key=lambda p: p.get('shots', 0), reverse=True)
        return sorted_players[:top_n]
    
    def get_goals(self) -> List[Dict]:
        """Get all goals scored"""
        if not self.event_data:
            return []
        
        events = self.event_data.get('events', [])
        return [e for e in events if e.get('event_type') == 'goal']
    
    def get_assists(self) -> List[Dict]:
        """Get all assists"""
        if not self.event_data:
            return []
        
        events = self.event_data.get('events', [])
        return [e for e in events if e.get('event_type') == 'assist']
    
    def get_passes(self, successful_only: bool = False) -> List[Dict]:
        """Get all passes (optionally only successful)"""
        if not self.event_data:
            return []
        
        events = self.event_data.get('events', [])
        passes = [e for e in events if e.get('event_type') == 'pass']
        
        if successful_only:
            passes = [p for p in passes if p.get('successful', False)]
        
        return passes
    
    def get_shots(self) -> List[Dict]:
        """Get all shots"""
        if not self.event_data:
            return []
        
        events = self.event_data.get('events', [])
        return [e for e in events if e.get('event_type') == 'shot']
    
    def get_final_score(self) -> Dict:
        """Get final score by team"""
        if not self.match_summary:
            return {'team_0': 0, 'team_1': 0}
        
        summary = self.match_summary.get('summary', {})
        teams = summary.get('teams', {})
        
        return {
            'team_0': teams.get('team_0', {}).get('goals', 0),
            'team_1': teams.get('team_1', {}).get('goals', 0)
        }
    
    def compute_player_of_match(self, weights: Optional[Dict] = None) -> Dict:
        """
        Compute Player of the Match based on weighted stats
        
        Args:
            weights: Dict with weights for each stat
                     Default: assists=10, passes=0.5, shots=3, distance=0.01, speed=2
        """
        if weights is None:
            weights = {
                'assists': 10,
                'passes_made': 0.5,
                'shots': 3,
                'distance_covered_meters': 0.01,
                'max_speed_ms': 2
            }
        
        players = self.get_player_stats()
        
        for player in players:
            value = 0
            for stat, weight in weights.items():
                value += player.get(stat, 0) * weight
            player['match_value'] = value
        
        if not players:
            return {}
        
        return max(players, key=lambda p: p.get('match_value', 0))
    
    def print_summary(self):
        """Print a comprehensive match summary"""
        print("=" * 60)
        print("⚽ FOOTBALL MATCH SUMMARY")
        print("=" * 60)
        
        # Final score
        score = self.get_final_score()
        print(f"\n🏆 FINAL SCORE")
        print(f"   Team 0: {score['team_0']} goals")
        print(f"   Team 1: {score['team_1']} goals")
        
        # Goals
        goals = self.get_goals()
        if goals:
            print(f"\n⚽ GOALS ({len(goals)})")
            for i, goal in enumerate(goals, 1):
                frame = goal.get('frame', '?')
                team = goal.get('scoring_team', '?')
                print(f"   {i}. Frame {frame} - Team {team}")
        
        # Top assisters
        print(f"\n🅰️  TOP ASSISTERS")
        for i, player in enumerate(self.get_top_assisters(3), 1):
            pid = player['player_id']
            assists = player['assists']
            print(f"   {i}. Player {pid}: {assists} assists")
        
        # Top passers
        print(f"\n📊 TOP PASSERS")
        for i, player in enumerate(self.get_top_passers(3), 1):
            pid = player['player_id']
            passes = player['passes_made']
            print(f"   {i}. Player {pid}: {passes} passes")
        
        # Top distance
        print(f"\n🏃 MOST DISTANCE COVERED")
        for i, player in enumerate(self.get_most_distance_covered(3), 1):
            pid = player['player_id']
            dist = player['distance_covered_meters']
            print(f"   {i}. Player {pid}: {dist:.1f} meters")
        
        # Player of the Match
        potm = self.compute_player_of_match()
        if potm:
            print(f"\n🌟 PLAYER OF THE MATCH")
            print(f"   Player {potm['player_id']}")
            print(f"   - Match Value: {potm['match_value']:.1f}")
            print(f"   - Assists: {potm.get('assists', 0)}")
            print(f"   - Passes: {potm.get('passes_made', 0)}")
            print(f"   - Shots: {potm.get('shots', 0)}")
            print(f"   - Distance: {potm.get('distance_covered_meters', 0):.1f}m")
        
        print("\n" + "=" * 60)


def main():
    """Main function to demonstrate usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Query football match data')
    parser.add_argument('--data-dir', default='results/data', 
                       help='Path to data directory')
    parser.add_argument('--summary', action='store_true',
                       help='Print full match summary')
    parser.add_argument('--top-assisters', type=int, metavar='N',
                       help='Show top N assisters')
    parser.add_argument('--top-passers', type=int, metavar='N',
                       help='Show top N passers')
    parser.add_argument('--player-of-match', action='store_true',
                       help='Show Player of the Match')
    parser.add_argument('--goals', action='store_true',
                       help='Show all goals')
    parser.add_argument('--score', action='store_true',
                       help='Show final score')
    
    args = parser.parse_args()
    
    # Initialize reader
    reader = MatchDataReader(args.data_dir)
    
    # Handle commands
    if args.summary:
        reader.print_summary()
        return
    
    if args.score:
        score = reader.get_final_score()
        print(f"Team 0: {score['team_0']} - Team 1: {score['team_1']}")
    
    if args.goals:
        goals = reader.get_goals()
        print(f"\n⚽ Goals: {len(goals)}")
        for goal in goals:
            print(f"  Frame {goal.get('frame')}: Team {goal.get('scoring_team')}")
    
    if args.top_assisters:
        print(f"\n🅰️  Top {args.top_assisters} Assisters:")
        for i, player in enumerate(reader.get_top_assisters(args.top_assisters), 1):
            print(f"  {i}. Player {player['player_id']}: {player['assists']} assists")
    
    if args.top_passers:
        print(f"\n📊 Top {args.top_passers} Passers:")
        for i, player in enumerate(reader.get_top_passers(args.top_passers), 1):
            print(f"  {i}. Player {player['player_id']}: {player['passes_made']} passes")
    
    if args.player_of_match:
        potm = reader.compute_player_of_match()
        if potm:
            print(f"\n🌟 Player of the Match: Player {potm['player_id']}")
            print(f"   Match Value: {potm['match_value']:.1f}")
            print(f"   Assists: {potm['assists']}, Passes: {potm['passes_made']}, "
                  f"Shots: {potm['shots']}")
    
    # Default: show summary if no args
    if not any([args.score, args.goals, args.top_assisters, 
                args.top_passers, args.player_of_match]):
        reader.print_summary()


if __name__ == "__main__":
    main()
