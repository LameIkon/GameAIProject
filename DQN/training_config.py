# Training configuration
TRAINING_STEPS = 5000000
TRAINING_SEED = 0

# Evaluation configuration
EVALUATION_GAMES = 100
EVALUATION_TURN_LIMIT = 3000
EVALUATION_SEED_START = 0

# Game configuration
TURN_LIMIT = 250

# Game reward values
REWARDS = {
    "death": -1,
    "win": 0,
    "apple": 1,
    "step": -0.01
}
