from collections import deque
import numpy as np

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

def calculate_accessible_space(board, own_snake, next_head, will_grow):
    width, height = board["width"], board["height"]

    #Occupied spaces
    blocked_spaces = set()

    for snake in board["snakes"]:
        for part in snake["body"]:
            blocked_spaces.add((part["x"], part["y"]))

    # Condition for if The tail moves away, unless we eat food
    if not will_grow:
        tail = own_snake["body"][-1]
        blocked_spaces.discard((tail["x"], tail["y"])) # don't consider tail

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
            queue.append((next_x, next_y)) # add this space to queue to check its neighbors

    return accessible_space


def get_directional_space(board, own_snake):
    head_x, head_y = own_snake["head"]["x"], own_snake["head"]["y"]
    width, height = board["width"], board["height"]

    food_positions = set()

    for food in board["food"]:
        food_positions.add((food["x"], food["y"]))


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

        will_grow = next_head in food_positions # if we get an apple in that position

        available_spaces = calculate_accessible_space(board, own_snake, next_head, will_grow)

        # Normalize between 0 and 1
        space_values.append(available_spaces / (width * height))

    return space_values