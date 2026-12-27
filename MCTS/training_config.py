# Training configuration
SEED = 0

# Evaluation configuration
EVALUATION_GAMES = 100
EVALUATION_TURN_LIMIT = 3000
EVALUATION_SEED_START = 0


# Blackout Mode
BLACKOUT_MODE = False
BLACKOUT_VIEW_RADIUS = 1

# HISSS settings
BATTLESNAKE_CONFIG = {
    "w": 11,
    "h": 11,
    "num_players": 4,
    "min_food": 1,
    "food_spawn_chance": 0,
    "all_actions_legal": True,
    #"view_radius": 5
}

# Game reward values
REWARDS = {
    "death": -2,
    "win": 0.0,
    "apple": 1.0,
    "step": -0.01,

    # Additional Rewarding factor
    "head_collision_kill": 0.5,
    "body_collision_kill": 0.1,
}