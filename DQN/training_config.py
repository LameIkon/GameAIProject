# Training configuration
TRAINING_STEPS = 250000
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
    "win": 0.0,
    "apple": 1.0,
    "step": -0.01,

    # Additional Rewarding factor
    "head_collision_kill": 0.5,
    "body_collision_kill": 0.1,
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