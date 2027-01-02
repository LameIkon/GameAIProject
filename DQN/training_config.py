# Training configuration
TRAINING_STEPS = 250000
TRAINING_SEED = 0

# Evaluation configuration
EVALUATION_GAMES = 1000
EVALUATION_TURN_LIMIT = 3000
EVALUATION_SEED_START = 0
EVALUATION_OPPONENT = 1 # It needs to be greater than THRESHOLD_STEPS_BEFORE_SWITCHING

# Replay - used only on already existing models
REPLAY_ENABLED = True
REPLAY_SEED = 4

# Game configuration
TURN_LIMIT = 250 # No idea what it does but it is used. Changing this value didn't seem to change anything in training

# Blackout Mode
BLACKOUT_MODE = False
BLACKOUT_VIEW_RADIUS = 5

# When to switch to DQN copy agent
OPPONENT_SWITCHING = True
THRESHOLD_STEPS_BEFORE_SWITCHING = 100000
THRESHOLD_SAVE_AGENT = 90000  # when we want to save copy of dqn agent
THRESHOLD_SAVE_INCREMENT = 5000  # subsequent threshold for getting a new agent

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
    "death": -5,
    "win": 2,
    "apple": 0.6,
    "step": -0.01,

    # Additional Rewarding factor
    "head_collision_kill": 0.9,
    "body_collision_kill": 0.6,
    "opponent_killed": 0.5,
}

# just if opponents die


# DQN parameters
OPTIONS = dict(
    device="cpu",
    learning_rate=0.0001,
    buffer_size=1000000,
    learning_starts=256,
    gamma=0.99,
    train_freq=4,
    target_update_interval=10000,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.15,
    policy_kwargs=dict(net_arch=[32, 32])
)