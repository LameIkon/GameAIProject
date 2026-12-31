import heapq
from collections import deque

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

""" Used as observations """
def calculate_directional_space(board, own_snake, ate_previous_turn=False):
    """
    Calculates the proportion of reachable board space for each direction.
    Returns a normalized value between 0 and 1 for each direction.
    A Higher value indicates more space
    """

    head = (
        own_snake["head"]["x"],
        own_snake["head"]["y"]
    )
    board_size = board["width"] * board["height"]

    space_values = []

    for direction in range(4):
        next_head = get_adjacent_position(head, direction, board)

        if next_head is None:
            space_values.append(0)
            continue

        # Occupied spaces
        own_blocked, opponent_blocked = get_blocked_positions(board, own_snake, next_head, ate_previous_turn)
        blocked_spaces = own_blocked | opponent_blocked

        # The proposed head position needs to be in an available space
        if next_head in blocked_spaces:
            space_values.append(0)
            continue

        # Calculate the reachable space from the proposed head position
        available_spaces = calculate_flood_fill_space(board, next_head, blocked_spaces)
        space_values.append(available_spaces / board_size)

    return space_values
def find_nearest_food_path(board, own_snake, ate_previous_turn):
    """
    Finds the nearest food position by using A* to navigate through obstacles.
    Returns optimal direction, distance to food and the food in question
    """

    food_positions = get_food_positions(board)

    if not food_positions:
        return None, None, None

    best_direction = None
    best_distance = float("inf")
    best_food = None

    for food in food_positions:
        direction, distance = path_finding_algorithm(board, own_snake, food, ate_previous_turn)

        if distance is None:
            continue

        if distance < best_distance:
            best_direction = direction
            best_distance = distance
            best_food = food

    if best_food is None:
        return None, None, None

    return best_direction, best_distance, best_food
def get_opponent_move_options(board, own_snake):
    """
    Predicts which direction opponents might move
    Returns dictionary of opponents:
        Current head, possible moves, length
    """
    opponent_predictions = {}

    for opponent in board["snakes"]:
        if opponent["id"] == own_snake["id"]:
            continue

        current_head, predictions = get_legal_opponent_moves(opponent, board)

        opponent_predictions[opponent["id"]] = {
            "current_head": current_head,
            "possible_moves": predictions,
            "length": len(opponent["body"]),
        }

    return opponent_predictions
def calculate_wall_proximity(head, board):
    """
        Calculates the proximity  of snakes head to each wall
        Higher value indicates that the head is closer to the wall.
        returns dictionary of normalized proximity between 0-1 for each direction
    """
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
def calculate_directional_space_loss(board, own_snake, ate_previous_turn):
    """
    Calculates the proportion of reachable space lost after each possible direction.
    Returns four normalized values for each direction.
    Higher value means we have lost more space to work with
    """

    head_position = (own_snake["head"]["x"], own_snake["head"]["y"])
    board_size = board["width"] * board["height"]


    # Blocked spaces
    own_blocked, opponent_blocked = get_blocked_positions(board, own_snake, head_position, ate_previous_turn)
    blocked_spaces = own_blocked | opponent_blocked

    # Current accessible space
    current_space = calculate_flood_fill_space(board, head_position, blocked_spaces)

    space_loss = []

    # Check neighboring positions
    for direction in range(4):
        predicted_head_position = get_adjacent_position(head_position, direction, board)

        if predicted_head_position is None:
            space_loss.append(1.0) #
            continue

        new_space = calculate_reachable_space_after_move(board, own_snake, predicted_head_position, ate_previous_turn)

        # Compare the situation
        loss = max(0, current_space - new_space) / board_size

        space_loss.append(min(loss, 1.0))

    return space_loss
def calculate_safe_directions(board, own_snake, ate_previous_turn):
    """
    Checks which movement directions are safe from immediate collisions.
    Returns list of four binary values: 0 or 1.
    1 indicates a safe move; 0 indicates an unsafe move.
    """
    head = (
        own_snake["head"]["x"],
        own_snake["head"]["y"]
    )

    safe_directions = []

    for direction in range(4):
        next_head = get_adjacent_position(head, direction, board)

        if next_head is None:
            safe_directions.append(0)
            continue

        own_blocked, opponent_blocked = get_blocked_positions(board, own_snake, next_head, ate_previous_turn)
        blocked_spaces = own_blocked | opponent_blocked

        safe_directions.append(int(next_head not in blocked_spaces))

    return safe_directions
def calculate_post_move_escape_space(board, own_snake, ate_previous_turn):
    """
    Calculates reachable space after each possible movement.
    Simulates the snake's body movement, including tail movement and growth.
    Returns list of four normalized reachable-space values in DELTAS order.
    """
    board_size = board["width"] * board["height"]

    head = (
        own_snake["head"]["x"],
        own_snake["head"]["y"]
    )

    escape_space = []

    for direction in range(4):
        next_head = get_adjacent_position(head, direction, board)

        if next_head is None:
            escape_space.append(0.0)
            continue

        reachable_cells = calculate_reachable_space_after_move(board, own_snake, next_head, ate_previous_turn)
        escape_space.append(reachable_cells / board_size)

    return escape_space
def find_nearest_opponent_path(board, own_snake, ate_previous_turn):
    """
    Finds the nearest opponent position by using A* to navigate through obstacles.
    Returns optimal direction, distance to opponent head and the opponent in question
    """

    best_direction = None
    best_distance = float("inf")
    nearest_opponent = None

    for snake in board["snakes"]:
        if snake["id"] == own_snake["id"]:
            continue

        head = (snake["head"]["x"], snake["head"]["y"])
        direction, distance = path_finding_algorithm(board, own_snake, head, ate_previous_turn)

        if distance is None:
            continue

        if distance < best_distance:
            best_direction = direction
            best_distance = distance
            nearest_opponent = head

    if nearest_opponent is None:
        return None, None, None

    return best_direction, best_distance, nearest_opponent
def calculate_food_race_advantage(board, own_snake, ate_previous_turn):
    _, own_distance, target_food = find_nearest_food_path(board, own_snake, ate_previous_turn)

    if own_distance is None:
        return 0.0

    opponent_distances = []

    # Calculate each opponent's distance to the same food
    for opponent in board["snakes"]:
        if opponent["id"] == own_snake["id"]:
            continue

        _, distance = path_finding_algorithm(board, opponent, target_food, False)

        if distance is not None:
            opponent_distances.append(distance)

    # No opponent can reach the food
    if not opponent_distances:
        return 1.0

    nearest_opponent_distance = min(opponent_distances)

    # Positive = we are closer
    # Negative = opponent is closer
    max_distance = board["width"] + board["height"]

    advantage = (nearest_opponent_distance - own_distance) / max_distance

    return max(-1.0, min(1.0, advantage))


"""Helper methods for reusable code"""

""" Navigation Logic """
def get_adjacent_position(position, direction, board):
    delta_x, delta_y = DELTAS[direction]

    next_position = (
        position[0] + delta_x,
        position[1] + delta_y,
    )

    width, height = board["width"], board["height"]

    # Skip positions if outside grid
    x, y = next_position

    if x < 0 or x >= width or y < 0 or y >= height:
        return None

    return next_position
def path_finding_algorithm(board, own_snake, target, ate_previous_turn):
    head = (own_snake["head"]["x"], own_snake["head"]["y"])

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


        # Check each direction
        for i in range(4):
            next_position = get_adjacent_position(position, i, board)

            if next_position is None:
                continue

            next_x, next_y = next_position


            # Get blocked spaces for this predicted direction
            own_blocked, opponent_blocked = get_blocked_positions(board, own_snake, next_position, ate_previous_turn)
            blocked_spaces = own_blocked | opponent_blocked


            # Always consider the target free, so remove it from blocked if it were, eg. enemy head
            blocked_spaces.discard(target)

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
def get_blocked_positions(board, selected_snake, next_head_destination, ate_previous_turn):
    """
    Returns all obstacle positions on board.
    The Selected snake's tail is excluded if it does not eat an apple the next turn
     """



    # Food Positions
    food_positions = get_food_positions(board)

    own_blocked = set()
    opponent_blocked = set()

    will_grow = will_snake_grow(next_head_destination, food_positions)  or ate_previous_turn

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
def calculate_flood_fill_space(board, start, blocked_spaces):
    width, height = board["width"], board["height"]


    # Check for accessible spaces
    visited_spaces = set() # initialized as empty

    queue = deque([start]) # adds proposed head position
    visited_spaces.add(start)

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
            next_position = (next_x, next_y)

            # Skip positions if outside grid
            if next_x < 0 or next_x >= width or next_y < 0 or next_y >= height:
                continue

            # Skip already visited positions
            if  next_position in visited_spaces:
                continue

            # Skip blocked positions
            if next_position in blocked_spaces:
                continue

            # we have now visited this space and can mark it as available
            visited_spaces.add(next_position)
            queue.append(next_position) # add this space to queue to check its neighbor

    return accessible_space

""" Prediction Logic"""
def calculate_reachable_space_after_move(board, own_snake, next_head, ate_previous_turn):

    food_positions = get_food_positions(board)
    new_body = simulate_snake_body(own_snake, next_head, food_positions, ate_previous_turn)

    own_blocked, opponent_blocked = get_blocked_positions(board, own_snake, next_head, ate_previous_turn)

    blocked_spaces = own_blocked | opponent_blocked

    if next_head in blocked_spaces:
        return 0

    # update blocked positions using the simulated body
    blocked_spaces = set(new_body[1:]) | opponent_blocked

    return calculate_flood_fill_space(board, next_head, blocked_spaces)
def simulate_snake_body(own_snake, next_head, food_positions, ate_previous_turn):
    body = []
    for body_part in own_snake["body"]:
        body.append((body_part["x"], body_part["y"]))

    will_grow = will_snake_grow(next_head, food_positions) or ate_previous_turn

    if will_grow:
        new_body = [next_head] + body
    else:
        new_body = [next_head] + body[:-1]

    return new_body

""" Food Logic """
def will_snake_grow(next_head, food_positions):
    return next_head in food_positions
def get_food_positions(board):
    return {(food["x"], food["y"]) for food in board["food"]}

""" Opponents Logic"""
def get_legal_opponent_moves(opponent, board):
    """
    Predicts what legal moves opponents makes
    """
    head = (
        opponent["head"]["x"],
        opponent["head"]["y"]
    )


    predictions = []

    for direction in range(4):
        next_position = get_adjacent_position(head, direction, board)

        if next_position is None:
            continue

        own_blocked, opponent_blocked = get_blocked_positions(board, opponent, next_position, False)

        blocked_spaces = own_blocked | opponent_blocked

        if next_position in blocked_spaces:
            continue

        predictions.append(next_position)

    return head, predictions


