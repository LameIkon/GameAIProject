import heapq
from collections import deque
import numpy as np

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

def calculate_accessible_space(board, own_snake, next_head):
    width, height = board["width"], board["height"]

    #Occupied spaces
    blocked_spaces = get_blocked_spaces(board, own_snake, next_head)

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
    head = (own_snake["head"]["x"], own_snake["head"]["y"])
    width, height = board["width"], board["height"]

    # Food Positions
    food_positions = set()

    for food in board["food"]:
        food_positions.add((food["x"], food["y"]))

    #Occupied spaces
    blocked_spaces = set()

    for snake in board["snakes"]:
        if snake["id"] == own_snake["id"]:
            continue

        for part in snake["body"]:
            blocked_spaces.add((part["x"], part["y"]))

    # Own body
    own_body = set()

    for part in own_snake["body"]:
        own_body.add((part["x"], part["y"]))

    tail = (own_snake["body"][-1]["x"], own_snake["body"][-1]["y"])

    # A* search
    queue = []
    counter = 0

    # estimated total cost, actual cost so far, counter, current position, path taken to reach position
    # in short: total cost, actual cost, counter/identifier, position, path
    heapq.heappush(queue, (0, 0, counter, head, []))
    visited_spaces = {head}

    while queue:
        _, cost, _, position, path = heapq.heappop(queue)

        # Check if reached food goal
        if position in food_positions:
            if not path:
                return None, 0, position
            return path[0], cost, position

        x, y = position

        for i, (delta_x, delta_y) in enumerate(DELTAS):
            next_position = (x + delta_x, y + delta_y)
            next_x, next_y = next_position

            # Skip positions if outside grid
            if next_x < 0 or next_x >= width or next_y < 0 or next_y >= height:
                continue

            # Check if we eat food
            will_grow = next_position in food_positions

            # Check for collisions
            if next_position in blocked_spaces:
                continue
            if will_grow:
                if next_position in own_body:
                    continue
            else:
                if next_position in own_body and next_position != tail:
                    continue

            if next_position in visited_spaces:
                continue

            visited_spaces.add(next_position)

            new_path = path + [i]
            new_cost = cost + 1

            # Find the Manhattan distance to the nearest food
            nearest_food_distance = 1000.0

            for food_x, food_y in food_positions:
                distance = abs(next_x - food_x) + abs(next_y - food_y)

                if distance < nearest_food_distance:
                    nearest_food_distance = distance

            heuristic = nearest_food_distance

            counter += 1

            heapq.heappush(queue, (new_cost + heuristic, new_cost, counter, next_position, new_path))

    return  None, None, None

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
        blocked_spaces = get_blocked_spaces(board, opponent, (next_x, next_y))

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

def get_blocked_spaces(board, snake=None, next_head=None):
    blocked_spaces = set()

    # Food Positions
    food_positions = set()
    for food in board["food"]:
        food_positions.add((food["x"], food["y"]))

    will_grow = False
    if next_head is not None:
        will_grow = next_head in food_positions


    for found_snake in board["snakes"]:
        for part in found_snake["body"]:
            blocked_spaces.add((part["x"], part["y"]))

        # Exclude tail if predicted won't grow
        if snake is not None and found_snake["id"] == snake["id"]:
            if not will_grow:
                tail = found_snake["body"][-1]
                blocked_spaces.discard((tail["x"], tail["y"]))

    return blocked_spaces
