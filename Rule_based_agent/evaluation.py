import csv
import argparse
import random
from collections import Counter
from pathlib import Path
from contextlib import closing

import numpy as np
from hisss_tools import new_game, board, advance, seed_native
from rbagent import move as rb_move

import training_config



DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))

DIRECTION_NAMES = {
    0: "UP",
    1: "RIGHT",
    2: "DOWN",
    3: "LEFT"
}


def evaluate_model(nr_runs=training_config.EVALUATION_GAMES, seed_start=training_config.EVALUATION_SEED_START, output_file=None,):
    results = []

    wins = 0
    draws = 0
    losses = 0

    for i in range(nr_runs):
        seed = seed_start + i
        random.seed(seed)  # Match rule-based opponents' tie breaking across runs.
        total = 0.0
        apples_eaten = 0
        turns = 0
        head_to_head_wins = 0
        body_collision_kills = 0

        outcome = "turn_limit"
        final_length = None

        last_action = None
        last_direction = None
        last_head = None
        last_destination = None


        real_rng = np.random.default_rng(seed)

        ate_previous_turn = False

        with closing(new_game(seed)) as game:
            for turn in range(training_config.EVALUATION_TURN_LIMIT + 1):

                if training_config.BLACKOUT_MODE:
                    view_radius = training_config.BLACKOUT_VIEW_RADIUS
                else:
                    view_radius = None


                state = board(game, view_radius)

                if not state["board"]["snakes"]:
                    break

                if turn == training_config.EVALUATION_TURN_LIMIT:
                    break

                action = int(rb_move(state))

                last_action = action
                last_direction = DIRECTION_NAMES[action]

                own_snake = state["you"]

                head_x = own_snake["head"]["x"]
                head_y = own_snake["head"]["y"]

                dx, dy = DELTAS[action]

                last_head = (head_x, head_y)
                last_destination = (head_x + dx, head_y + dy)



                seed_native(real_rng.integers(2**31 - 1))

                reward, done, ate, body_kills, head_kills = advance(game, action, 1, None)

                total += reward
                apples_eaten += int(ate)
                head_to_head_wins += head_kills
                body_collision_kills += body_kills

                turns = game.turns_played

                if done:
                    alive = game.players_alive()

                    if game.num_players_alive() == 0:
                        outcome = "draw"
                        draws += 1
                    elif 0 in alive and game.num_players_alive() == 1:
                        outcome = "win"
                        wins += 1
                    else:
                        outcome = "loss"
                        losses += 1

                    break

            final_state = board(game)
            you = final_state.get("you", {})

            elimination = you.get("elimination") or {}
            cause_of_death = elimination.get("cause", "survived")
            elimination_turn = elimination.get("turn")
            final_length = you.get("length")

            if outcome == "turn_limit":
                draws += 1

        results.append({
            "game": i + 1,
            "seed": seed,
            "turns": turns,
            "apples_eaten": apples_eaten,
            "total_reward": round(total, 3),
            "final_length": final_length,
            "cause_of_death": cause_of_death,
            "elimination_turn": elimination_turn,
            "last_action": last_action,
            "last_direction": last_direction,
            "last_head": last_head,
            "last_destination": last_destination,
            "head_collision_kills": head_to_head_wins,
            "body_collision_kills": body_collision_kills,
            "outcome": outcome,
        })

        print(
            f"Game {i + 1}/{nr_runs}: "
            f"{outcome}, {turns} turns, "
            f"{apples_eaten} apples, "
            f"reward {total:.2f}, "
            f"cause of death {cause_of_death}"
        )

    # values
    turns = [result["turns"] for result in results]
    apples = [result["apples_eaten"] for result in results]
    length = [result["final_length"] for result in results]
    rewards = [result["total_reward"] for result in results]

    # Set output file path
    if output_file is None:
        output_file = Path("rule_based_evaluation.csv")

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save game results to CSV
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Build evaluation summary
    summary = []

    summary.append("\n========== CONFIGURATION ==========")

    summary.append("\n---------- HISSS configurations ----------")
    for setting_name, setting_value in training_config.BATTLESNAKE_CONFIG.items():
        summary.append(f"{setting_name}: {setting_value}")
    summary.append(f"Blackout_mode: {training_config.BLACKOUT_MODE}")
    summary.append(f"Blackout_view_radius: {training_config.BLACKOUT_VIEW_RADIUS}")

    summary.append("\n---------- Evaluation configurations ----------")
    summary.append(f"Number of games: {nr_runs}")
    summary.append(f"Evaluation seed start: {seed_start}")
    summary.append(f"Evaluation turn limit: {training_config.EVALUATION_TURN_LIMIT}")

    summary.append("\n========== EVALUATION SUMMARY ==========")
    summary.append(f"Games: {nr_runs}")
    summary.append(f"Wins: {wins}")
    summary.append(f"Draws: {draws}")
    summary.append(f"Losses: {losses}")

    summary.append("\n---------- Kills statistics ----------")
    total_head_collision_kills = sum(result["head_collision_kills"] for result in results)
    total_body_collision_kills = sum(result["body_collision_kills"] for result in results)
    summary.append(f"head collision kills: {total_head_collision_kills}")
    summary.append(f"body collision kills: {total_body_collision_kills}")

    summary.append("\n---------- Average ----------")
    summary.append(f"Average turns: {np.mean(turns):.2f}")
    summary.append(f"Average apples: {np.mean(apples):.2f}")
    summary.append(f"Average length: {np.mean(length):.2f}")
    summary.append(f"Average reward: {np.mean(rewards):.2f}")

    summary.append("\n---------- Median ----------")
    summary.append(f"Median turns: {np.median(turns):.2f}")
    summary.append(f"Median apples: {np.median(apples):.2f}")
    summary.append(f"Median length: {np.median(length):.2f}")
    summary.append(f"Median reward: {np.median(rewards):.2f}")

    summary.append("\n---------- Causes of death ----------")

    death_causes = Counter()

    for result in results:
        cause = result["cause_of_death"]

        if cause != "survived":
            death_causes[cause] += 1

    if death_causes:
        for cause, count in death_causes.most_common():
            summary.append(f"{cause}: {count} ({count / nr_runs * 100:.1f}%)")
    else:
        summary.append("No deaths recorded.")

    # Convert summary into text
    summary_text = "\n".join(summary)


    # Skip these for print in console
    hidden_section = (
        "CONFIGURATION",
        "HISSS configurations",
        "DQN parameters",
        "Evaluation configurations",
        "Training configurations",
        "observation features",
        "Reward values"
    )

    console_summary = []
    skip_section = False

    for line in summary:
        heading = line.strip().strip("=").strip("-").strip()

        if line.strip().startswith(("==========", "----------")):
            skip_section = any(
                hidden in heading for hidden in hidden_section
            )

        if not skip_section:
            console_summary.append(line)

    # Print filtered summary to console
    print("\n".join(console_summary))

    # Save summary next to the CSV file
    summary_file = output_file.parent / "evaluation_summary.txt"
    summary_file.write_text(summary_text, encoding="utf-8")

    print(f"\nSaved game results to: {output_file}")
    print(f"Saved evaluation summary to: {summary_file}")

    return results



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--games", type=int, default=training_config.EVALUATION_GAMES)
    parser.add_argument("--seed-start", type=int, default=training_config.EVALUATION_SEED_START)

    args = parser.parse_args()
    evaluate_model(nr_runs=args.games, seed_start=args.seed_start)
