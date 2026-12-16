"""Learn which direction to move in solo Battlesnake by playing games in HISSS.

Run: python dqn_train.py --seed 0 --steps 20000
Complete the two marked steps in train(). All other code in this file is supplied.
Deep reinforcement learning is pretty easy to do,
once you figured out the state representation and the rewards.
"""
import argparse
import csv
from math import ceil
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from hisss_tools import DELTAS, TURN_LIMIT, new_game, board, advance, replay, seed_native
from prep_observation import prepare_observation
from contextlib import closing

observation_number = 11
sparring_partner = None

class SoloEnv(gym.Env):
    """Stable Baselines3 requires the game to use the Gymnasium framework.
     Here we wrap the efficient version of Battlesnake, called "HISSS"
     such that it complies with Gymnasium's reset and step methods.

    The agent chooses one of four direction IDs and receives seven observation
    values (todo: this value needs to be adjusted when you change the prepare_observations).
    HISSS applies the game rules; this class just forwards information in the right format.
    """
    action_space = gym.spaces.Discrete(4)
    # todo: update the shape (third parameter) to match whatever you return in prepare_observations
    observation_space = gym.spaces.Box(-1., 1., (observation_number,), dtype=np.float32)
    def __init__(self):
        self.game, self.history, self.steps = None, [], 0

    def reset(self, *, seed=None, options=None):
        """Start a new episode and return (first observation, extra info)."""
        super().reset(seed=seed)
        self.close()
        # Draw a new HISSS seed for each game from the seeded Gymnasium generator.
        # Only score and apples restart here; steps and history span all episodes.
        self.game = new_game(self.np_random.integers(2**31-1))
        self.score, self.apples = 0., 0
        return prepare_observation(board(self.game)), {}

    def step(self, action):
        """Apply one move and return (next observation, reward, terminated, truncated, info)."""
        reward, dead, ate = advance(self.game, action)
        self.steps += 1
        self.score += reward
        self.apples += ate
        turns = self.game.turns_played
        capped = not dead and turns >= TURN_LIMIT
        # Both endings finish an episode. Only death rules out future rewards;
        # at the artificial turn limit DQN can still use the final board's Q-value.
        if dead or capped:
            self.history.append((self.steps, self.score, self.apples, turns))
        # After death, seven zeros keep the expected shape; there is no next decision.
        # todo: update the shape (first parameter) to match whatever you return in prepare_observations
        obs = np.zeros(observation_number, np.float32) if dead else prepare_observation(board(self.game))
        return obs, reward, dead, capped, {}

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None

class MultiEnv(gym.Env):
    """Stable Baselines3 requires the game to use the Gymnasium framework.
     Here we wrap the efficient version of Battlesnake, called "HISSS"
     such that it complies with Gymnasium's reset and step methods.

    The agent chooses one of four direction IDs and receives seven observation
    values (todo: this value needs to be adjusted when you change the prepare_observations).
    HISSS applies the game rules; this class just forwards information in the right format.
    """
    action_space = gym.spaces.Discrete(4)
    # todo: update the shape (third parameter) to match whatever you return in prepare_observations
    observation_space = gym.spaces.Box(-1., 1., (observation_number,), dtype=np.float32)
    def __init__(self):
        self.game, self.history, self.steps = None, [], 0

    def reset(self, *, seed=None, options=None):
        """Start a new episode and return (first observation, extra info)."""
        super().reset(seed=seed)
        self.close()
        # Draw a new HISSS seed for each game from the seeded Gymnasium generator.
        # Only score and apples restart here; steps and history span all episodes.
        self.game = new_game(self.np_random.integers(2**31-1))
        self.score, self.apples = 0., 0
        return prepare_observation(board(self.game)), {}

    def step(self, action):
        """Apply one move and return (next observation, reward, terminated, truncated, info)."""
        reward, dead, ate = advance(self.game, action, self.steps, sparring_partner)
        self.steps += 1
        self.score += reward
        self.apples += ate
        turns = self.game.turns_played
        capped = not dead and turns >= TURN_LIMIT
        # Both endings finish an episode. Only death rules out future rewards;
        # at the artificial turn limit DQN can still use the final board's Q-value.
        if dead or capped:
            self.history.append((self.steps, self.score, self.apples, turns))
        # After death, seven zeros keep the expected shape; there is no next decision.
        # todo: update the shape (first parameter) to match whatever you return in prepare_observations
        obs = np.zeros(observation_number, np.float32) if dead else prepare_observation(board(self.game))
        return obs, reward, dead, capped, {}

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None


def train(seed, steps, folder):
    """Train one network and return (trained model, history of completed episodes).

    seed selects the random run. steps counts moves across games, not games or
    network updates. folder is where we save the policy and the episode log.

    1. Create one DQN agent. Its MlpPolicy is a feed-forward network: seven
       observations go in and four Q-values come out, one per direction.
    2. Let that same agent play and learn in blocks of up to 1,000 moves.
       Splitting the run into blocks lets us print progress while it trains.
       SB3 stores transitions in a replay buffer, samples earlier experience
       and updates the network. We do not need to write those updates ourselves.
    """
    import torch
    torch.set_num_threads(1)
    env = MultiEnv()
    # The two hidden layers have 32 neurons each. After collecting initial experience,
    # SB3 trains every four moves. Epsilon stays at 0.15 so the snake keeps exploring.
    options = dict(device="cpu",
                   learning_rate=0.0001,
                   buffer_size=1000000,
                   learning_starts=256,
                   gamma=0.99,
                   train_freq=4,
                   target_update_interval=10000,
                   exploration_initial_eps=1.0,
                   exploration_final_eps=0.05,
                   policy_kwargs=dict(net_arch=[32,32])
                   )
    # TODO 1.1: Replace None with an SB3 DQN. Give it "MlpPolicy", our env and seed,
    # TODO 2.1: Try to replace DQN with PPO and see if it does better after training
    # and unpack options as keyword arguments. Create it once so it retains experience.
    model = DQN("MlpPolicy", env, seed=seed, **options)

    if model is None:
        raise NotImplementedError("Set the model two lines above.")
    try:
        steps_left = steps
        threshold_save_agent = 10000 # when we want to save copy of dqn agent
        threshold_save_increment = 5000 # subsequent threshold for getting a new agent

        number_of_blocks = ceil(steps / 2000)
        folder.mkdir(parents=True, exist_ok=True)
        #for _ in range(number_of_blocks):
        while steps_left > 0:
            block_steps = min(1000, steps_left)
            # TODO 1.2: Replace the exception with a call to the model's learn method.
            # Use block_steps for total_timesteps; the last block may be shorter. Set
            # reset_num_timesteps to False so progress continues across blocks.
            ##raise NotImplementedError("Train your agent here.")
            model.learn(total_timesteps=block_steps, reset_num_timesteps=False)
            steps_left -= block_steps
            if threshold_save_agent >= steps-steps_left:
                threshold_save_agent += threshold_save_increment
                model.save(folder / f"sparring_dqn.zip")
                global sparring_partner
                sparring_partner = DQN.load(folder / f"sparring_dqn.zip")

            # Report on the average performance in the last 20 recently completed games
            recent = env.history[-20:]
            if recent:
                means = np.mean(recent, axis=0)
                print(f"{model.num_timesteps} steps trained | {steps_left} steps left | average of last {len(recent)} episodes: "
                      f"score {means[1]:.2f}, apples {means[2]:.1f}, turns {means[3]:.1f}")
        # The deployment script reads dqn.zip. The CSV keeps one row per finished game.

        # TODO 2.2: replace the name of the model to be saved once you added PPO above
        model.save(folder/"dqn.zip")
        with (folder/"training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["training_step","episode_return","apples","turns"])
            writer.writerows(env.history)
        return model, env.history
    finally:
        env.close()


def visualize(model, history, folder, seed):
    """See how training progressed, then watch what the agent learned.

    1. In training.png each dot is a completed game, placed at the training step
       where it ended. The line averages up to 20 games to make the trend visible.
    2. In greedy.gif we play one game. Now we always choose a move with
       the highest predicted Q-value. There are no random exploration moves or
       weight updates, so this replay can look different from the training games
       and should usually perform better.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10,3), layout="constrained")
    for col, (ax, label) in enumerate(zip(axes, ["Return","Apples","Turns"]), start=1):
        if history:
            data = np.array(history)
            w = min(20, len(data))
            ax.scatter(data[:,0], data[:,col], s=3, alpha=0.2)
            ax.plot(data[w-1:,0], np.convolve(data[:,col], np.ones(w)/w, "valid"))
        ax.set(xlabel="Training steps", ylabel=label)
    fig.suptitle("Exploratory training episodes and trailing mean (up to 20 episodes)")
    fig.savefig(folder/"training.png", dpi=130)
    plt.close(fig)
    def greedy(game):
        action, _ = model.predict(prepare_observation(board(game)), deterministic=True)
        return int(action)
    replay(greedy, seed+1000000, folder/"greedy.gif", "DQN: greedy replay")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000000)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 4 or args.seed < 0:
        parser.error("Use a positive multiple of four steps and a nonnegative seed.")
    # Change --seed to repeat the experiment; each seed and budget gets its own folder.
    folder = Path("results")/f"dqn_seed{args.seed}_steps{args.steps}"
    model, history = train(args.seed, args.steps, folder) # you can comment this out and assign the model directly if want to use same model
    visualize(model, history, folder, args.seed)

    # eval code
    NR_RUNS = 10
    WINS = 0
    DRAWS = 0
    LOSSES = 0

    for i in range(NR_RUNS):
        from PIL import Image, ImageDraw

        total = 0.
        seed = i
        real_rng = np.random.default_rng(seed)

        # Uncomment this only if we want to use a already trained model. remember to comment out: model, history = train(args.seed, args.steps, folder), a bit above
        #model = DQN.load("C:\\Users\\johan\\Documents\\Repositories\\GameAIProject\\DQN\\results\\dqn_seed1_steps20000\\sparring_dqn.zip", device="cpu")


        sparring_partner = DQN.load(
            "C:\\Users\\johan\\Documents\\GitHub\\GameAIProject\\DQN\\results\\dqn_seed3_steps2000000\\sparring_dqn.zip", device="cpu")

        def greedy(game):
            action, _ = model.predict(prepare_observation(board(game)), deterministic=True)
            return int(action)
        policy = greedy

        with closing(new_game(seed)) as game:
            for turn in range(TURN_LIMIT + 1):
                state = board(game)
                live = bool(state["board"]["snakes"])

                if not live or turn == TURN_LIMIT:
                    break
                action = policy(game)
                # Simulations may consume native random draws: give real play its own seed stream.
                seed_native(real_rng.integers(2 ** 31 - 1))
                reward, _, ate = advance(game, action, 1,
                                         sparring_partner)  # remember to change step count to display in gif replay
                total += reward
                if game.is_terminal():
                    if game.num_players_alive() == 0:
                        DRAWS += 1
                    elif 0 in game.players_alive() and game.num_players_alive() == 1:
                        WINS += 1
                    else:
                        LOSSES += 1
                    break
            else:
                DRAWS += 1

        print(f"Replay: {turn} turns, return {total:.2f}, wins: {WINS}, Draws: {DRAWS} Losses: {LOSSES}")

