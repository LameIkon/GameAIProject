import numpy as np
from fontTools.designspaceLib.types import clamp
from board_calculations import get_directional_space, find_food_path

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def prepare_observation(state):
    # Convert one Battlesnake board dictionary into the seven inputs of our network.
    """
    nearest opponent head
    number of food available
    distance to nearest wall
    turns taken
    """

    this_board, own_snake = state["board"], state["you"]

    """
    Board representation: 5 channels x 11 x 11 = 605 values (11 is the board size)
    """
    board_representation = get_board_representation(this_board, own_snake).flatten()

    ## List for opponent snakes
    opponents = []

    ## For collecting opponent snake info/data
    for snake in this_board["snakes"]:
        if snake["id"] == own_snake["id"]:
            continue

        opponents.append({
            "id": snake["id"],
            "head": (snake["head"]["x"], snake["head"]["y"]),
            "body": [(part["x"], part["y"]) for part in snake["body"]],
            "length": snake["length"],
        })

    ## Makes returning opponents snake length possible (Must be within -1.0 & 1.0) (3 values)
    opponents_length = tuple(min(snake["length"] / 100, 1) for snake in opponents)
    opponents_length = (opponents_length + (0, 0, 0))[:3]


    ## Own snake length (1 value)
    board_size = this_board["width"] * this_board["height"]
    our_snake_length = own_snake["length"] / board_size


    own_head_x, own_head_y = own_snake["head"]["x"], own_snake["head"]["y"]
    body = [(p["x"], p["y"]) for p in own_snake["body"]]
    blocked = body if len(body) < own_snake["length"] else body[:-1]
    own_moves_safe = [
        0 <= own_head_x + dx < this_board["width"]
        and 0 <= own_head_y + dy < this_board["height"]
        and (own_head_x + dx, own_head_y + dy)
        not in blocked
        for dx, dy in DELTAS]


    # Closest food
    food = min(this_board["food"], key=lambda p: (abs(p["x"] - own_head_x) + abs(p["y"] - own_head_y), p["x"], p["y"]),
               default=own_snake["head"])

    # food distance
    #food_distance = abs(food["x"] - own_head_x) + abs(food["y"] - own_head_y) / (this_board["width"] + this_board["height"] -2)
    food_direction, food_path_distance = find_food_path(this_board, own_snake)

    if food_path_distance is None:
        food_path_distance = 0.0
        food_reachable = 0.0
    else:
        food_path_distance = min(food_path_distance / board_size, 1)
        food_reachable = 1.0

    # food Count
    food_count = clamp(len(this_board["food"]) / 10, 0, 1)

    # Check if opponent body is blocking own snakes head
    opponents_blocking = [False, False, False, False]
    for body_part in own_snake["body"]:
        if own_snake["head"]["y"] == body_part["y"]:
            if own_snake["head"]["x"] + 1 == body_part["x"]:
                opponents_blocking[1] = True
            if own_snake["head"]["x"] - 1 == body_part["x"]:
                opponents_blocking[3] = True
        if own_snake["head"]["x"] == body_part["x"]:
            if own_snake["head"]["y"] + 1 == body_part["y"]:
                opponents_blocking[0] = True
            if own_snake["head"]["y"] - 1 == body_part["y"]:
                opponents_blocking[2] = True

    # Wall distance (4 values)
    wall_distances = [
        own_head_x / (this_board["width"] - 1),
        (this_board["width"] - 1 - own_head_x) / (this_board["width"] - 1),
        own_head_y / (this_board["height"] - 1),
        (this_board["height"] - 1 - own_head_y) / (this_board["height"] - 1)
    ]

    # accessible space direction relative to board size (4 values)
    directional_space = get_directional_space(this_board, own_snake)


    # assess the ratio in which snakes body can fit in the accessible space (4 values)
    directional_space_ratio = []
    for space in directional_space:
        ratio = space * board_size / own_snake["length"]
        ratio = min(ratio,1)
        directional_space_ratio.append(ratio)

    # Food urgency (1 value)
    food_urgency = 1 - (own_snake["health"] / 100)


    additional_features = np.array([

        # Own body blocking (4 values)
        *own_moves_safe,

        # Opponents blocking (4 values)
        #*opponents_blocking,

        # amount of accessible space in each direction (4 values)
        *directional_space,

        # assess the ratio in which snakes body can fit in the accessible space (4 values)
        *directional_space_ratio,

        # nearest food direction (2 values)
        (food["x"] - own_head_x) / (this_board["width"] - 1),
        (food["y"] - own_head_y) / (this_board["height"] - 1),

        # Food distance (1 value)
        food_path_distance,

        # food is reachable (1 value)
        food_reachable,

        # amount of food (1 value)
        #food_count,

        # Own health (1 value)
        own_snake["health"] / 100,

        # How urgent it needs food. Just another representation of health (1 value)
        food_urgency,

        # Opponent lengths (3 values)
        #*opponents_length,

        # Our length (1 value)
        our_snake_length,

        # Distance to wall (4 values)
        *wall_distances

    ]).astype(np.float32)

    #return  np.concatenate((board_representation, additional_features)).astype(np.float32)
    return  additional_features.astype(np.float32)

def get_board_representation(this_board, own_snake):
    width, height = this_board["width"], this_board["height"]

    """
    This function is designed to figure out which part of the board is occupied by something or not.
    -   0 means the space is empty
    -   1 means the space is occupied
    """

    # Board channels
    board = np.zeros((5, height, width), dtype=np.float32) # Board of 6 arrays with a matrix shape based on height and width

    # Channel 0: Own Head
    own_head_x, own_head_y = own_snake["head"]["x"], own_snake["head"]["y"]
    board[0, own_head_y, own_head_x] = 1

    # Channel 1: Own Body
    for part in own_snake["body"]:
        board[1, part["y"], part["x"]] = 1

    # Channel 2 and 3: Enemy head and body
    for snake in this_board["snakes"]:
        if snake["id"] == own_snake["id"]:
            continue

        # Enemy head
        enemy_head_x, enemy_head_y = snake["head"]["x"], snake["head"]["y"]
        board[2, enemy_head_y, enemy_head_x] = 1

        # Enemy body
        for body in snake["body"]:
            board[3, body["y"], body["x"]] = 1

    # Channel 4: Food
    for food in this_board["food"]:
        board[4, food["y"], food["x"]] = 1

    return board