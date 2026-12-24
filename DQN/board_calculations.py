import heapq
from collections import deque
import numpy as np

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

def calculate_accessible_space(board, own_snake, next_head):
    width, height = board["width"], board["height"]

    #Occupied spaces
    own_blocked, opponent_blocked = get_blocked_spaces(board, own_snake, next_head)

    blocked_spaces = own_blocked | opponent_blocked

    # The proposed head position needs to be in an available space
    if next_head in blocked_spaces:
        return 0

    # Check for accessible spaces
    visited_spaces = set() # initialized as empty

    queue = deque([next_head]) # adds proposed head position
    visited_spaces.add(next_head)

    accessible_space = 0 # amount of free space in that direction

    # Flood out to check all remaining space
    while queue:
        tile = queue.popleft()
        x, y = tile

        accessible_space += 1

        # Check neighboring positions
        for delta_x, delta_y in DELTAS:
            next_x = x + delta_x
            next_y = y + delta_y

            # Skip positions if outside grid
            if next_x < 0 or next_x >= width or next_y < 0 or next_y >= height:
                continue

            # Skip already visited positions
            if  (next_x, next_y) in visited_spaces:
                continue

            # Skip blocked positions
            if (next_x, next_y) in blocked_spaces:
                continue

            # we have now visited this space and can mark it as available
            visited_spaces.add((next_x, next_y))
            queue.append((next_x, next_y)) # add this space to queue to check its neighbo

    return accessible_space

def get_directional_space(board, own_snake):
    head_x, head_y = own_snake["head"]["x"], own_snake["head"]["y"]
    width, height = board["width"], board["height"]

    space_values = []

    # Check neighboring positions
    for delta_x, delta_y in DELTAS:
        next_x = head_x + delta_x
        next_y = head_y + delta_y

        # Skip positions if outside grid
        if next_x < 0 or next_x >= width or next_y < 0 or next_y >= height:
            space_values.append(0) # That direction has a value of 0. meaning it's a dead end
            continue

        next_head = (next_x, next_y)

        available_spaces = calculate_accessible_space(board, own_snake, next_head)

        # Normalize between 0 and 1
        space_values.append(available_spaces / (width * height))

    return space_values

def find_food_path(board, own_snake):
    food_positions = get_food_positions(board)

    if not food_positions:
        return None, None, None

    best_direction = None
    best_distance = float("inf")
    best_food = None

    for food in food_positions:
        direction, distance = path_finding_algorithm(board, own_snake, food)

        if distance is None:
            continue

        if distance < best_distance:
            best_direction = direction
            best_distance = distance
            best_food = food

    if best_food is None:
        return None, None, None

    return best_direction, best_distance, best_food

def path_finding_algorithm(board, own_snake, target):
    head = (own_snake["head"]["x"], own_snake["head"]["y"])
    width, height = board["width"], board["height"]

    # A* search
    queue = []
    counter = 0

    # estimated total cost, actual cost so far, counter, current position, path taken to reach position
    # in short: total cost, actual cost, counter/identifier, position, path
    heapq.heappush(queue, (0, 0, counter, head, None))
    g_score = {head: 0}

    while queue:
        _, cost, _, position, direction = heapq.heappop(queue)

        # Ignore outdated entries
        if cost != g_score.get(position):
            continue

        # Check if reached goal
        if position == target:
            return direction, cost


        x, y = position

        # Check each direction
        for i, (delta_x, delta_y) in enumerate(DELTAS):
            next_position = (x + delta_x, y + delta_y)
            next_x, next_y = next_position

            # Skip positions if outside grid
            if next_x < 0 or next_x >= width or next_y < 0 or next_y >= height:
                continue

            # Get blocked spaces for this predicted direction
            own_blocked, opponent_blocked = get_blocked_spaces(board, own_snake, next_position)
            blocked_spaces = own_blocked | opponent_blocked

            # Check obstacles
            if next_position in blocked_spaces:
                continue

            new_cost = cost + 1

            # Update if this is a shorter path
            if new_cost >= g_score.get(next_position, float("inf")):
                continue

            g_score[next_position] = new_cost

            if direction is None: # First move from the starting position
                new_direction = i
            else: # Keep the direction of the first move
                new_direction = direction

            heuristic = abs(next_x - target[0]) + abs(next_y - target[1])
            counter += 1

            heapq.heappush(queue, (new_cost + heuristic, new_cost, counter, next_position, new_direction))

    return None, None

def predict_opponent_moves(opponent, board):
    width, height = board["width"], board["height"]
    head = opponent["head"]

    current_head = (head["x"], head["y"])
    predictions = []

    for delta_x, delta_y in DELTAS:
        next_x = head["x"] + delta_x
        next_y = head["y"] + delta_y

        # Skip positions if outside grid
        if next_x < 0 or next_x >= width or next_y < 0 or next_y >= height:
            continue

        # Skip blocked positions
        own_blocked, opponent_blocked = get_blocked_spaces(board, opponent, (next_x, next_y))
        blocked_spaces = own_blocked | opponent_blocked

        if (next_x, next_y) in blocked_spaces:
            continue

        predictions.append((next_x, next_y))

    return current_head, predictions

def predict_all_opponents(board, own_snake):
    opponent_predictions = {}

    for opponent in board["snakes"]:
        if opponent["id"] == own_snake["id"]:
            continue

        current_head, predictions = predict_opponent_moves(opponent, board)

        opponent_predictions[opponent["id"]] = {
            "current_head": current_head,
            "possible_moves": predictions,
            "length": len(opponent["body"]),
        }

    return opponent_predictions

def get_blocked_spaces(board, selected_snake, next_head_destination):
    # Food Positions
    food_positions = get_food_positions(board)

    own_blocked = set()
    opponent_blocked = set()

    will_grow = will_snake_grow(next_head_destination, food_positions)

    for snake in board["snakes"]:
        for part in snake["body"]:
            position = (part["x"], part["y"])

            if snake["id"] == selected_snake["id"]:
                own_blocked.add(position)
            else:
                opponent_blocked.add(position)

        # Exclude own tail if it will move
        if snake["id"] == selected_snake["id"] and not will_grow:
            tail = snake["body"][-1]
            own_blocked.discard((tail["x"], tail["y"]))

    return own_blocked, opponent_blocked

def get_food_positions(board):
    return {(food["x"], food["y"]) for food in board["food"]}

def will_snake_grow(next_head, food_positions):
    return next_head in food_positions

def calculate_wall_proximity(head, board):
    width, height = board["width"], board["height"]
    head_x, head_y = head["x"], head["y"]

    distances = {
        "left": head_x,
        "right": width - 1 - head_x,
        "down": head_y,
        "up": height - 1 - head_y,
    }

    proximity = {}

    for direction, distance in distances.items():
        proximity[direction] = 1.0 / (distance + 1)

    return proximity