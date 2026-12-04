import numpy as np

DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def prepare_observation(state):
    # Convert one Battlesnake board dictionary into the seven inputs of our network.
    """
    Opponents pos = nej
    Opponent head = skal have
    size of body = done
    size of opponents = done


    """
    this_board, own_snake = state["board"], state["you"]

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

    ## Makes returning opponents snake length possible (Must be within -1.0 & 1.0)
    opponents_length = tuple(min(snake["length"] / 100, 1) for snake in opponents)
    opponents_length = (opponents_length + (0, 0, 0))[:3]

    # print(*opponents_length)

    ## Makes returning our snake length possible
    our_snake_length = min(own_snake["length"] / 100, 1)
    # print("our_snake_length", our_snake_length)

    x, y = own_snake["head"]["x"], own_snake["head"]["y"]
    body = [(p["x"], p["y"]) for p in own_snake["body"]]
    # HISSS may omit repeated tail cells; the official API includes them.
    # A single tail tip vacates its cell on the next move. A stacked tip stays blocked.

    blocked = body if len(body) < own_snake["length"] else body[:-1]
    own_moves_safe = [
        0 <= x + dx < this_board["width"] and 0 <= y + dy < this_board["height"] and (x + dx, y + dy) not in blocked
        for dx, dy in DELTAS]
    opponents_blocking = [False, False, False, False]

    ## For checking if opponent snake is blocking any directions
    for snake in this_board["snakes"]:
        if snake["id"] == own_snake["id"]:
            continue
        for body_part in snake["body"]:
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

    food = min(this_board["food"], key=lambda p: (abs(p["x"] - x) + abs(p["y"] - y), p["x"], p["y"]),
               default=own_snake["head"])

    return np.array(
        [*own_moves_safe, (food["x"] - x) / (this_board["width"] - 1), (food["y"] - y) / (this_board["height"] - 1),
         own_snake["health"] / 100, *opponents_length, our_snake_length, *tuple(opponents_blocking)], dtype=np.float32)
