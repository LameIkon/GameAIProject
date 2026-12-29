# Training configuration
SEED = 0

# Evaluation configuration
EVALUATION_GAMES = 50
EVALUATION_TURN_LIMIT = 3000
EVALUATION_SEED_START = 0


# Blackout Mode
BLACKOUT_MODE = True
BLACKOUT_VIEW_RADIUS = 5

# Iterations for MCTS
NUMBER_OF_ITERATIONS = 16 # How many iterations the evaluation will look at.
STARTING_ITERATION = 4 # Cannot be lower than 4.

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