"""Supplied board I/O, rendering and HTTP transport. No learner or search policy."""
import pathlib
from contextlib import closing
import json
import numpy as np

from rbagent import move as rb_move
from dqn_battlesnake import  choose_move as dqn_choose_move
from stable_baselines3 import DQN
import hisss
import training_config
from pathlib import Path




# HISSS order: up, right, down, left. All four moves are allowed, including collisions.
MOVES = ("up", "right", "down", "left")
MOVES_TO_ACTION = {"up": 0, "right": 1, "down": 2, "left": 3}
DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

project_dir = Path(__file__).resolve().parent

def seed_native(seed):
    from hisss.cpp.lib import CPP_LIB
    CPP_LIB.lib.set_seed(int(seed) % (2**31 - 1))  # Process-wide RNG in HISSS 1.3.0.


def new_game(seed):
    import hisss
    seed_native(seed)

    config = hisss.BattleSnakeConfig(**training_config.BATTLESNAKE_CONFIG)
    return hisss.BattleSnakeGame(config)


def board(game, view_radius=None):
    """Use the same input schema in training and in an official /move request."""
    import hisss

    if view_radius is None:
        return json.loads(hisss.to_battlesnake_json(game, player=0))
    else:
        view_radius_before = game.cfg.view_radius
        game.cfg.view_radius = view_radius
        state = hisss.to_battlesnake_json(game, player=0)
        game.cfg.view_radius = view_radius_before
        return state

    """
    view_radius_before = game.cfg.view_radius

    try:
        game.cfg.view_radius = view_radius
        return json.loads(hisss.to_battlesnake_json(game, player=0))
    finally:
        game.cfg.view_radius = view_radius_before

    """



def check_solo(state):
    b, rules = state["board"], state["game"].get("ruleset", {})
    if (len(b["snakes"]) != 1 or b.get("hazards") or
            rules.get("name", "solo") not in ("solo", "standard")):
        raise ValueError("Use a standard, hazard-free solo game.")


def from_battlesnake(state):
    """Start a new native search from this request, including stacked-tail length."""
    import hisss
    check_solo(state)
    b, s = state["board"], state["you"]
    rules = state["game"].get("ruleset", {}).get("settings", {})
    xy = lambda pts: [[p["x"], p["y"]] for p in pts]
    food = xy(b["food"])
    minimum = rules.get("minimumFood", 1)
    game = hisss.BattleSnakeGame(hisss.BattleSnakeConfig(
        w=b["width"], h=b["height"], num_players=1, all_actions_legal=True,
        init_turns_played=state["turn"], init_snake_pos={0:xy(s["body"])},
        init_snake_len=[s["length"]], init_snake_health=[s["health"]],
        init_food_pos=food, min_food=min(len(food), rules.get("minimumFood", 1)),
        food_spawn_chance=rules.get("foodSpawnChance", 15),
        #view_radius=5 # Added this, its for blackout gamemode
    ))
    if minimum > len(food):
        # HISSS validates initial food count separately from the next-turn spawn rule.
        # Keep this exact board, then reinitialise with its actual future minimum.
        current = game.get_state()
        game.cfg.min_food = minimum
        game.set_state(current)
    return game

def advance(game, action, step, sparring_partner):
    """ Old State before advancing """

    # Snakes data
    snakes = game.players_at_turn()

    # Snakes head position
    old_snakes_head_position = {}
    for i in snakes:
        old_snakes_head_position[i] = game.player_pos(i)[0] # Get snakes head position

    old_length = game.player_lengths()[0] # Our snake
    old_own_body = set(game.player_pos(0)[1:]) # Our snake body part positions
    #old_snakes_alive = game.players_alive() # Amount of snakes currently alive


    # Retrieve snake data in preparation to advance game
    step_count = step
    threshold_steps = training_config.THRESHOLD_STEPS_BEFORE_SWITCHING # 100000 # How long we will train with rule based agents. Remember to update in dqn.train also
    opponent_switching = training_config.OPPONENT_SWITCHING  # We are only training with rule based at the moment

    actions = []  # All snakes actions
    for i in snakes: # Snakes that will do a turn.
        if i == 0: # primary snake
            actions.append(int(action)) # add primary snake

        elif not opponent_switching or threshold_steps >= step_count: # RB opponents
            opponent_state = json.loads(hisss.to_battlesnake_json(game, player=i))
            opponent_action = rb_move(opponent_state)
            actions.append(int(opponent_action))  # add opponent
        else: # DQN opponents
            model = sparring_partner # DQN.load("C:\\Users\\johan\\Documents\\Repositories\\GameAIProject\\DQN\\results\\dqn_seed0_steps5000\\sparring_dqn.zip", device="cpu")
            opponent_state = json.loads(hisss.to_battlesnake_json(game, player=i))
            opponent_action = dqn_choose_move(opponent_state, model)
            actions.append(int(MOVES_TO_ACTION[opponent_action]))  # add opponent


    # Predict next head positions
    next_snakes_head_position = {}
    for i, snake_id in enumerate(snakes):
        action = actions[i]

        old_x, old_y = old_snakes_head_position[snake_id]
        move_x, move_y = DELTAS[action]

        new_x = old_x + move_x
        new_y = old_y + move_y

        next_snakes_head_position[snake_id] = (new_x, new_y)

    """ Advance game """
    game.step(tuple(actions)) # Game has now advanced

    # Who survived and died?
    alive_after = game.players_alive() # All snakes still alive
    is_dead = 0 not in alive_after # Our snake


    head_collision_kills = 0
    body_collision_kills = 0
    if not is_dead:
        for snake_id in snakes:
            if snake_id == 0: # Skip own snake
                continue

            """Check head to head collisions"""
            # Check if opponents moved towards the same tile as our snake
            same_destination = (next_snakes_head_position[snake_id] == next_snakes_head_position[0])

            # Who won?
            opponent_killed = snake_id not in alive_after
            we_survived = not is_dead

            if same_destination and opponent_killed and we_survived:
                head_collision_kills += 1 # if we collide with multiple snakes at the same time

            """Check if opponent collided with our body"""
            opponent_hit_body = (next_snakes_head_position[snake_id] in old_own_body)

            if opponent_hit_body and snake_id not in alive_after:
                body_collision_kills += 1



    # What happened? Which conditions were met?
    game_over = game.is_terminal()
    won = game_over and game.num_players_alive() == 1 and 0 in game.players_alive()
    ate_apple = int(not is_dead and game.player_lengths()[0] > old_length)


    reward = (
        training_config.REWARDS["death"] if is_dead
        else training_config.REWARDS["win"] if won
        else training_config.REWARDS["apple"] if ate_apple
        else training_config.REWARDS["step"]
    )

    # combine rewards with some constant factors
    reward += (
            (head_collision_kills * training_config.REWARDS["head_collision_kill"]) +
            (body_collision_kills * training_config.REWARDS["body_collision_kill"]))


    return reward, is_dead or game_over, ate_apple, body_collision_kills, head_collision_kills


def not_used():
    game = None
    # Opponents length
    length_reward = 0.4 # We consider ourselves the biggest to begin with
    for i, opponent_length in enumerate(game.player_lengths()):
        if i == 0:
            continue # Skip own player

        # If any opponents are bigger than us, then we consider it a negative
        if game.player_lengths()[0] <= opponent_length:
            length_reward -= 0.1
            break

    # Food logic
    game_state = None
    old_player_head_x = None
    old_player_head_y = None

    food_positions = game_state.food_pos

    new_player_head_x, new_player_head_y = game_state.snake_pos[0][0]

    food_distance_reward = 0
    closest_food = [0,0]
    closest_food_distance = 10000

    for food_x, food_y in food_positions:
        food_distance_x = abs(food_x - old_player_head_x)
        food_distance_y = abs(food_y - old_player_head_y)

        food_distance = food_distance_x + food_distance_y

        if food_distance < closest_food_distance:
            closest_food_distance = food_distance
            closest_food.insert(0, food_x)
            closest_food.insert(1, food_y)

    food_distance_x = abs(closest_food[0] - new_player_head_x)
    food_distance_y = abs(closest_food[1] - new_player_head_y)

    food_distance = food_distance_x + food_distance_y

    if closest_food_distance < food_distance: # we moved away from food
        food_distance_reward = 0#-0.03
    #else: # we moved closer to the food!
        #food_distance_reward = 0


    # Board setup
    # Check if player is touching walls

    # Player snake position
    #snake_body_position = []
    board_size = np.zeros((12, 12), dtype=np.float32)
    for row, col in game_state.snake_pos[0]:
        #snake_body_position.append((row, col))
        board_size[row, col] = 1 # these spots are occupied by our snake


    top_side = board_size[0, :]
    bottom_side = board_size[-1, :]
    left_side = board_size[:, 0]
    right_side = board_size[:, -1]

    #print(f"top: {np.sum(top_side)}, bot: {np.sum(bottom_side)}, left: {np.sum(left_side)}, right: {np.sum(right_side)}")

    total_count = np.sum(top_side) + np.sum(bottom_side) + np.sum(left_side) + np.sum(right_side)

    wall_touching_reward = 0
    if total_count >= 3:
        #print(f"{total_count} of our body touches a wall at step number {step_count}!")

        # Check if some percentage of body is touching wall and only count if snake is larger than 5
        wall_touching_threshold = total_count / game.player_lengths()[0]
        if wall_touching_threshold >= 0.2 and game.player_lengths()[0] >= 5:
            wall_touching_reward = -0.01



    return None



def rollout_moves(game):
    body = game.player_pos(0)
    x, y = body[0]
    occupied = body if game.player_lengths()[0] > len(body) else body[:-1]
    return [a for a, (dx, dy) in enumerate(DELTAS)
            if 0 <= x+dx < game.cfg.w and 0 <= y+dy < game.cfg.h
            and (x+dx, y+dy) not in occupied] or list(range(4))


def replay(policy, seed, gif, title):
    """Play one native game; policy(game) returns an action. Draw only for playback."""
    from PIL import Image, ImageDraw
    frames, apples, total = [], 0, 0.
    real_rng = np.random.default_rng(seed)

    sparring_path =(project_dir/"results"/f"dqn_seed{training_config.TRAINING_SEED}_steps{training_config.TRAINING_STEPS}"/"sparring_dqn.zip")
    sparring_partner = DQN.load(str(sparring_path), device="cpu")
    with closing(new_game(seed)) as game:
        for turn in range(training_config.EVALUATION_TURN_LIMIT + 1):
            state = board(game)
            live = bool(state["board"]["snakes"])
            im = Image.new("RGB", (468, 500), "#edf2f7")
            draw = ImageDraw.Draw(im)
            draw.text((12, 10), title, fill="#15243b")
            def tile(x,y):
                return (12+40*x, 30+160+40*(6-y), 50+40*x, 68+160+40*(6-y))

            for x in range(11):
                for y in range(11):
                    draw.rectangle(tile(x,y), fill="#15243b")
            for p in state["board"]["food"]:
                a,b,c,d = tile(p["x"],p["y"])
                draw.ellipse((a+8,b+8,c-8,d-8),fill="#ff6375")

            for snake in state["board"]["snakes"]:
                for segment in snake["body"]:
                    draw.rectangle(tile(segment["x"], segment["y"]), fill="#ffffff")
                draw.rectangle(tile(snake["body"][0]["x"], snake["body"][0]["y"]), fill="#ffffaa")

            if live:
                s = state["you"]
                for p in s["body"]:
                    draw.rectangle(tile(p["x"],p["y"]),fill="#358e9d")
                draw.rectangle(tile(s["head"]["x"],s["head"]["y"]),fill="#ffe193")
            draw.text((12, 484), f'Turn {turn} | Apples {apples} | Return {total:.2f}'+
                      (' | eliminated' if not live else ''), fill="#15243b")
            frames.append(im)
            if not live or turn == training_config.EVALUATION_TURN_LIMIT:
                break
            action = policy(game)
            # Simulations may consume native random draws: give real play its own seed stream.
            seed_native(real_rng.integers(2**31-1))
            reward, _, ate, _, _ = advance(game, action, 0, sparring_partner) # remember to change step count to display which agent in gif replay
            apples += ate
            total += reward
            if game.is_terminal():
                break
    gif.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=110, loop=0)
    print(f"Replay: {turn} turns, {apples} apples, return {total:.2f} -> {gif}")


def serve(move, port):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            self.reply(dict(apiversion="1", author="Game AI in Practice", color="#358e9d",
                            head="default", tail="default"))
        def do_POST(self):
            if self.path in ("/start", "/end"):
                self.reply({})
            elif self.path == "/move":
                try:
                    state = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    check_solo(state)
                    self.reply({"move": move(state)})
                except (ValueError, KeyError) as err:
                    self.reply({"error":str(err)}, 400)
            else:
                self.reply({}, 404)
        def log_message(self, *args):
            pass
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Listening on http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
