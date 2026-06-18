# 📊 Data Storage Guide - Where Everything Is Saved

Complete guide showing where each type of data (player records, goals, assists, pass networks, etc.) is stored in your football tracking system.

## 📁 Quick Reference

| What You're Looking For | File Location | Schema |
|------------------------|---------------|--------|
| **Player positions & tracking** | `results/data/frame_data.json` | Frame Data |
| **Goals scored** | `results/data/event_data.json` | Event Data |
| **Assists** | `results/data/event_data.json` | Event Data |
| **Passes** | `results/data/event_data.json` | Event Data |
| **Shots** | `results/data/event_data.json` | Event Data |
| **Individual player stats** | `results/data/player_stats.json` | Player Stats |
| **Pass networks** | `results/data/pass_networks.json` | Pass Network |
| **Match summary** | `results/data/match_summary.json` | Match Summary |
| **Player of the match** | `results/data/player_stats.json` + analysis | Player Stats |

---

## 📄 Detailed File Breakdown

### 1. **frame_data.json** - Frame-by-Frame Tracking
**Location:** `results/data/frame_data.json`

Contains every player's position, velocity, and team for each frame.

**What's inside:**
```json
{
  "frame_id": 1,
  "timestamp": 0.0,
  "players": [
    {
      "track_id": 5,              // Unique player ID (persistent across frames)
      "team": 0,                  // Team 0 or Team 1
      "bbox": {...},              // Bounding box on screen
      "position_world": {         // Real-world pitch coordinates (meters)
        "x": 52.5,
        "y": 34.0
      },
      "position_grid": {          // 16x16 grid position
        "row": 8,
        "col": 10
      },
      "velocity": {               // Movement speed
        "vx": 2.5,
        "vy": 0.3
      },
      "confidence": 0.95
    }
  ],
  "ball": {
    "position_world": {...},
    "velocity": {...}
  }
}
```

**Use this to:**
- Track individual player movements
- Create heatmaps
- Analyze player positioning
- See who was where at any moment

---

### 2. **event_data.json** - All Match Events
**Location:** `results/data/event_data.json`

Contains all detected events: passes, shots, goals, and assists.

#### 🎯 **GOALS SCORED**
```json
{
  "event_type": "goal",
  "event_id": "goal_1234",
  "frame": 1234,
  "scoring_team": 0,           // Which team scored
  "goal_side": "left",         // Which goal
  "position": {
    "x": 105.0,
    "y": 34.0
  }
}
```

#### 🅰️ **ASSISTS**
```json
{
  "event_type": "assist",
  "event_id": "assist_1230_5",
  "frame": 1230,
  "assister": {
    "player_id": 5,            // Player who made the assist
    "team": 0
  },
  "goal_scorer": {
    "player_id": 8             // Player who scored
  },
  "pass_distance_meters": 15.5,
  "time_to_goal_frames": 40
}
```

#### ⚽ **PASSES**
```json
{
  "event_type": "pass",
  "event_id": "pass_100_5",
  "frame_start": 100,
  "frame_end": 120,
  "passer": {
    "player_id": 5,
    "team": 0,
    "position": {"x": 30.0, "y": 34.0}
  },
  "receiver": {
    "player_id": 7,
    "team": 0,
    "position": {"x": 50.0, "y": 40.0}
  },
  "distance_meters": 22.5,
  "successful": true,
  "xt_gain": 0.05              // Expected Threat gained
}
```

#### 🥅 **SHOTS**
```json
{
  "event_type": "shot",
  "event_id": "shot_500_8",
  "frame": 500,
  "shooter": {
    "player_id": 8,
    "team": 0
  },
  "velocity_ms": 12.5,         // Shot speed (m/s)
  "distance_to_goal_meters": 18.0,
  "angle_degrees": 25.0,
  "target_goal": "left"
}
```

**Use this to:**
- See who scored goals
- Count assists for each player
- Analyze passing patterns
- Track shot attempts

---

### 3. **player_stats.json** - Individual Player Statistics
**Location:** `results/data/player_stats.json`

**🏆 THIS IS WHERE YOU FIND:**
- **Who has most passes**
- **Who has most assists**
- **Who covered most distance**
- **Who had highest speed**
- **Player of the Match candidates**

```json
{
  "players": [
    {
      "player_id": 5,
      "appearances": 1200,        // Frames player appeared in
      "first_frame": 1,
      "last_frame": 1200,
      "average_position": {
        "x": 45.0,               // Average field position
        "y": 34.0
      },
      "distance_covered_meters": 2450.5,    // Total distance
      "average_speed_ms": 1.8,              // Average speed
      "max_speed_ms": 7.2,                  // Top speed
      "passes_made": 45,                    // ⚽ Total passes
      "passes_received": 38,
      "shots": 3,                           // 🥅 Shots taken
      "assists": 2                          // 🅰️ Assists made
    },
    {
      "player_id": 8,
      "passes_made": 52,          // Player with most passes
      "assists": 4,               // Player with most assists
      "shots": 7,
      "distance_covered_meters": 3200.0,    // Covered most distance
      // ... more stats
    }
  ]
}
```

**Find Player of the Match by:**
1. Most assists → `"assists": 4`
2. Most passes → `"passes_made": 52`
3. Most distance → `"distance_covered_meters": 3200.0`
4. Most shots → `"shots": 7`
5. Highest average speed → `"max_speed_ms": 7.5`

---

### 4. **match_summary.json** - Overall Match Statistics
**Location:** `results/data/match_summary.json`

High-level match overview.

```json
{
  "summary": {
    "frames": {
      "total": 1200,
      "first": 1,
      "last": 1200
    },
    "events": {
      "total": 145,
      "passes": 98,
      "shots": 12,
      "goals": 3,
      "assists": 2
    },
    "teams": {
      "team_0": {
        "passes": 52,
        "pass_accuracy": 0.85,   // 85% pass accuracy
        "shots": 7,
        "goals": 2,
        "possession_pct": 55.0
      },
      "team_1": {
        "passes": 46,
        "pass_accuracy": 0.78,
        "shots": 5,
        "goals": 1,
        "possession_pct": 45.0
      }
    }
  }
}
```

**Use this to:**
- See final score (goals by team)
- Compare team performance
- Get pass accuracy for each team
- See possession percentages

---

### 5. **pass_networks.json** - Team Pass Networks
**Location:** `results/data/pass_networks.json`

Shows who passes to whom, connection strength, and player centrality.

```json
{
  "networks": [
    {
      "team_id": 0,
      "nodes": [
        {
          "player_id": 5,
          "degree": 15,              // Total connections
          "passes_made": 45,         // Outgoing passes
          "passes_received": 38,     // Incoming passes
          "average_position": {
            "x": 45.0,
            "y": 34.0
          }
        }
      ],
      "edges": [
        {
          "source": 5,               // Player 5
          "target": 8,               // passes to Player 8
          "weight": 12               // 12 times
        },
        {
          "source": 8,
          "target": 12,
          "weight": 8
        }
      ],
      "total_passes": 52
    }
  ]
}
```

**Use this to:**
- Visualize team passing patterns
- Find key playmakers (highest degree)
- See strongest connections between players
- Identify isolated players

---

## 🔍 How to Find Specific Information

### **"Who scored goals?"**
```
File: results/data/event_data.json
Filter: event_type == "goal"
Check: scoring_team and goal_scorer (from nearby assist/shot events)
```

### **"Who has the most assists?"**
```
File: results/data/player_stats.json
Sort by: "assists" field (descending)
Top player = most assists
```

### **"Who made the most passes?"**
```
File: results/data/player_stats.json
Sort by: "passes_made" field (descending)
Top player = most passes
```

### **"Who has the most value in the game?" (Player of Match)**
```
File: results/data/player_stats.json
Consider:
  - Most assists
  - Most passes_made
  - Highest distance_covered_meters
  - Most shots
  - Highest max_speed_ms
  
Combine metrics or use weighted scoring:
  Player Value = (assists × 10) + (passes_made × 0.5) + (shots × 3) + (distance × 0.01)
```

### **"Pass network between players?"**
```
File: results/data/pass_networks.json
Look at: edges array
Example: source: 5, target: 8, weight: 12
Means: Player 5 passed to Player 8 twelve times
```

### **"Who covered the most distance?"**
```
File: results/data/player_stats.json
Sort by: "distance_covered_meters" field (descending)
```

### **"What was the final score?"**
```
File: results/data/match_summary.json
Check: summary.teams.team_0.goals vs summary.teams.team_1.goals
```

---

## 🎨 Visualizations

All visual outputs are in: `results/visualizations/`

- **frame_XXXXXX.jpg** - Individual frames showing:
  - Player positions with IDs
  - Team colors
  - Ball position
  - Event markers (pass arrows, shot indicators)

---

## 💡 Pro Tips

### Reading JSON Files in Python:
```python
import json

# Load player stats
with open('results/data/player_stats.json', 'r') as f:
    data = json.load(f)
    players = data['players']
    
    # Find player with most assists
    top_assister = max(players, key=lambda p: p['assists'])
    print(f"Top assister: Player {top_assister['player_id']} with {top_assister['assists']} assists")
    
    # Find player of the match (by distance + assists + passes)
    for player in players:
        value = (player['assists'] * 10 + 
                player['passes_made'] * 0.5 + 
                player['distance_covered_meters'] * 0.01)
        player['match_value'] = value
    
    potm = max(players, key=lambda p: p['match_value'])
    print(f"Player of the Match: Player {potm['player_id']}")
```

### Reading JSON Files in Excel/Spreadsheet:
1. Open Excel
2. Data → Get Data → From File → From JSON
3. Select the JSON file
4. Use Power Query to flatten the data

### Reading JSON Files in JavaScript:
```javascript
fetch('results/data/player_stats.json')
  .then(response => response.json())
  .then(data => {
    const players = data.players;
    
    // Find player with most assists
    const topAssister = players.reduce((max, p) => 
      p.assists > max.assists ? p : max
    );
    console.log('Top assister:', topAssister);
  });
```

---

## 📊 Summary

Your football tracking system saves **5 main JSON files** in `results/data/`:

1. **frame_data.json** → Player positions every frame
2. **event_data.json** → Goals, assists, passes, shots
3. **player_stats.json** → Individual player records ⭐
4. **match_summary.json** → Overall match statistics
5. **pass_networks.json** → Passing connections between players

**For quick player rankings, use `player_stats.json` - it has everything you need!**
