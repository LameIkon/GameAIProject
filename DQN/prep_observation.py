import numpy as np
import training_config
import board_calculations

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

def prepare_observation(state, ate_previous_turn=False):
    features = get_observation_features(state, ate_previous_turn)
    return np.array(list(features.values()), dtype=np.float32)

def get_observation_size(state):
    return len(get_observation_features(state))

def get_observation_features(state, ate_previous_turn=False):
    this_board = state["board"]
    board_size = this_board["width"] * this_board["height"]

    # Our snake Data
    own_snake = state["you"]
    own_head_x, own_head_y = own_snake["head"]["x"], own_snake["head"]["y"]
    body = [(p["x"], p["y"]) for p in own_snake["body"]]
    blocked = body if len(body) < own_snake["length"] else body[:-1]
    own_tail_x, own_tail_y = body[-1]

    # Own movement safety
    safe_directions = board_calculations.calculate_safe_directions(this_board, own_snake, ate_previous_turn)

    # Closest food
    #food = min(this_board["food"], key=lambda p: (abs(p["x"] - own_head_x) + abs(p["y"] - own_head_y), p["x"], p["y"]), default=own_snake["head"])

    # A* food path
    food_direction, raw_food_path_distance, target_food = board_calculations.find_nearest_food_path(this_board, own_snake, ate_previous_turn)

    max_distance = (this_board["width"] - 1) + (this_board["height"] - 1)
    if raw_food_path_distance is None:
        food_path_distance = 0.0
        food_reachable = 0.0
        food_health_margin = -1.0
    else:
        food_path_distance = 1.0 / (1.0 + raw_food_path_distance)
        food_reachable = 1.0

        # Check if we are within margin of reaching food before starving
        food_health_margin = (own_snake["health"] - raw_food_path_distance) / 100

    if target_food is None:
        food_x = own_head_x
        food_y = own_head_y
    else:
        food_x, food_y = target_food


    # accessible space direction relative to board size
    directional_space = board_calculations.calculate_directional_space(this_board, own_snake, ate_previous_turn)

    # assess the ratio in which snakes body can fit in the accessible space
    directional_space_ratio = []
    for space in directional_space:
        ratio = space * board_size / own_snake["length"]
        ratio = np.log1p(ratio) / np.log1p(board_size)
        directional_space_ratio.append(ratio)

    ## Own snake length
    our_snake_length = own_snake["length"] / board_size

    # Food urgency
    food_urgency = 1 - (own_snake["health"] / 100)

    # Wall distance
    wall_distances = [
        own_head_x / (this_board["width"] - 1),
        (this_board["width"] - 1 - own_head_x) / (this_board["width"] - 1),
        own_head_y / (this_board["height"] - 1),
        (this_board["height"] - 1 - own_head_y) / (this_board["height"] - 1)
    ]

    # Wall proximity
    wall_proximity = board_calculations.calculate_wall_proximity(own_snake["head"], this_board)

    # Predict opponents moving direction
    opponent_predictions = board_calculations.get_opponent_move_options(this_board, own_snake)
    opponent_threats = [None, None, None, None] # Indicate between negative, 0, positive. negative = we are larger, 0 = equal, positive = we are smaller
    opponent_threat_presence = [0.0, 0.0, 0.0, 0.0] # sets to 1 if opponent can enter that space
    head_to_head_danger = [0.0, 0.0, 0.0, 0.0] # Binary indicator. 1 indicates we will die in this collision

    for prediction in opponent_predictions.values():

        opponent_length = prediction["length"]

        length_difference = (opponent_length - len(own_snake["body"])) / board_size

        for move in prediction["possible_moves"]:
            dx = move[0] - own_head_x
            dy = move[1] - own_head_y

            if (dx, dy) in DELTAS:
                direction_index = DELTAS.index((dx, dy))

                opponent_threat_presence[direction_index] = 1.0 # Opponent head can enter that tile
                current_threat = opponent_threats[direction_index] # Tile direction

                if opponent_length >= len(own_snake["body"]):
                    head_to_head_danger[direction_index] = 1.0

                if current_threat is None:
                    opponent_threats[direction_index] = length_difference
                else: # reason current threat is none is for the max logic. Otherwise we cant compare with snakes smaller than us
                    opponent_threats[direction_index] = max(
                        opponent_threats[direction_index],
                        length_difference
                    )

    finalize_opponent_threats = []

    for threat in opponent_threats:
        if threat is None:
            finalize_opponent_threats.append(0.0)
        else:
            finalize_opponent_threats.append(threat)
    opponent_threats = finalize_opponent_threats


    total_opponents = training_config.BATTLESNAKE_CONFIG.get("num_players") -1
    alive_opponents = 0

    for snake in this_board["snakes"]:
        if snake["id"] == own_snake["id"]:
            continue
        alive_opponents += 1

    # Normalize value
    if total_opponents == 0:
        opponents_alive_ratio = -1.0
    else:
        opponents_alive_ratio = alive_opponents / total_opponents

    directional_space_loss = board_calculations.calculate_directional_space_loss(this_board, own_snake, ate_previous_turn)

    post_move_escape_space = board_calculations.calculate_post_move_escape_space(this_board, own_snake, ate_previous_turn)

    # A* opponent path
    opponent_direction, found_opponent_path_distance, target_opponent = board_calculations.find_nearest_opponent_path(this_board, own_snake, ate_previous_turn)

    if found_opponent_path_distance is None:
        opponent_path_distance = -1
    else:
        opponent_path_distance  = 1.0 / (1.0 + found_opponent_path_distance)

    if target_opponent is None:
        opponent_head_x = 0.0
        opponent_head_y = 0.0
    else:
        opponent_head_x = (target_opponent[0] - own_head_x) / (this_board["width"] - 1)
        opponent_head_y = (target_opponent[1] - own_head_y) / (this_board["height"] - 1)

    food_race_advantage = board_calculations.calculate_food_race_advantage(this_board, own_snake, ate_previous_turn)


    # REMEMBER new features must get added as last element. It acts like a queue for evaluation. Iteration number says what iteration it got introduced
    features = {

        # Iteration 1 - refactored in iteration 35
        "own_moves_safe_up": safe_directions[0],
        "own_moves_safe_right": safe_directions[1],
        "own_moves_safe_down": safe_directions[2],
        "own_moves_safe_left": safe_directions[3],

        # Removed in iteration 30 - added again in iteration 31
        "food_direction_x": (food_x - own_head_x) / (this_board["width"] - 1),
        "food_direction_y": (food_y - own_head_y) / (this_board["height"] - 1),

        "health": own_snake["health"] / 100,

        #Iteration 5
        "directional_space_up": directional_space[0],
        "directional_space_right": directional_space[1],
        "directional_space_down": directional_space[2],
        "directional_space_left": directional_space[3],


        # Iteration 6
        "own_snake_length": our_snake_length,

        # Iteration 8 - Only existed in this iteration
        #"food_urgency": food_urgency,

        # Iteration 9
        "wall_distance_left": wall_distances[0],
        "wall_distance_right": wall_distances[1],
        "wall_distance_down": wall_distances[2],
        "wall_distance_up": wall_distances[3],

        # Iteration 10
        "directional_space_ratio_up": directional_space_ratio[0],
        "directional_space_ratio_right": directional_space_ratio[1],
        "directional_space_ratio_down": directional_space_ratio[2],
        "directional_space_ratio_left": directional_space_ratio[3],

        # Iteration 11
        #"food_path_distance": food_path_distance,

        # Iteration 12 - updated logic in iteration 14
        #"food_reachable": food_reachable,

        # Iteration 13
        "food_health_margin":food_health_margin,

        # Iteration 16
        #"own_tail_direction_x": (own_tail_x - own_head_x) / (this_board["width"] - 1),
        #"own_tail_direction_y": (own_tail_y - own_head_y) / (this_board["height"] - 1),

        # Iteration 18 - only existed in this iteration (code removed)
        #"isolated_space": current_isolated_space,

        # Iteration 20
        "opponent_threat_up": opponent_threats[0] / 3,
        "opponent_threat_right": opponent_threats[1] / 3,
        "opponent_threat_down": opponent_threats[2] / 3,
        "opponent_threat_left": opponent_threats[3] / 3,

        # Iteration 21
        "opponent_threat_presence_up": opponent_threat_presence[0],
        "opponent_threat_presence_right": opponent_threat_presence[1],
        "opponent_threat_presence_down": opponent_threat_presence[2],
        "opponent_threat_presence_left": opponent_threat_presence[3],

        # Iteration 26
        "opponents_alive": opponents_alive_ratio,

        # Iteration 30
        "food_path_up": float(food_direction == 0),
        "food_path_right": float(food_direction == 1),
        "food_path_down": float(food_direction == 2),
        "food_path_left": float(food_direction == 3),

        # Iteration 34
        "wall_proximity_left": wall_proximity["left"],
        "wall_proximity_right": wall_proximity["right"],
        "wall_proximity_down": wall_proximity["down"],
        "wall_proximity_up": wall_proximity["up"],

        # Iteration 35
        "space_loss_up": directional_space_loss[0],
        "space_loss_right": directional_space_loss[1],
        "space_loss_down": directional_space_loss[2],
        "space_loss_left": directional_space_loss[3],

        # Iteration 36 - Post-move escape space
        "escape_space_up": post_move_escape_space[0],
        "escape_space_right": post_move_escape_space[1],
        "escape_space_down": post_move_escape_space[2],
        "escape_space_left": post_move_escape_space[3],

        # Iteration 46
        "opponent_path_up": float(opponent_direction == 0),
        "opponent_path_right": float(opponent_direction == 1),
        "opponent_path_down": float(opponent_direction == 2),
        "opponent_path_left": float(opponent_direction == 3),

        # Iteration 47
        "opponent_path_distance": opponent_path_distance,

        # Iteration 49
        "opponent_head_x": opponent_head_x,
        "opponent_head_y": opponent_head_y ,

        # Iteration 50
        "head_to_head_danger_up": head_to_head_danger[0],
        "head_to_head_danger_right": head_to_head_danger[1],
        "head_to_head_danger_down": head_to_head_danger[2],
        "head_to_head_danger_left": head_to_head_danger[3],

        # Iteration 54
        "food_race_advantage": food_race_advantage,
    }
    return features
