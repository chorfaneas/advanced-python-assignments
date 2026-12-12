# -*- coding: utf-8 -*-
import random
import matplotlib.pyplot as plt
import statistics
import os

WINNING_MOVES = {
    'R': 'S',
    'S': 'P',
    'P': 'R'
}


def evaluate_round(move1, move2):

    if move1 == move2:
        return (0, 0)
    elif WINNING_MOVES[move1] == move2:
        return (1, -1)
    else:
        return (-1, 1)


def create_initial_sequence(w_tuple):

    r_count, p_count, s_count = w_tuple
    sequence = (['R']*r_count) + (['P']*p_count) + (['S']*s_count)
    return sequence


def simulate_expected_scores(w1, w2, simulations=10000):

    base_seq1 = create_initial_sequence(w1)
    base_seq2 = create_initial_sequence(w2)

    assert len(base_seq1) == len(base_seq2)

    n_rounds = len(base_seq1)

    player1_total_scores = []
    player2_total_scores = []

    for _ in range(simulations):

        seq1 = base_seq1.copy()
        seq2 = base_seq2.copy()
        random.shuffle(seq1)
        random.shuffle(seq2)

        current_sim_score1 = 0
        current_sim_score2 = 0

        for i in range(n_rounds):
            s1, s2 = evaluate_round(seq1[i], seq2[i])
            current_sim_score1 += s1
            current_sim_score2 += s2

        player1_total_scores.append(current_sim_score1)
        player2_total_scores.append(current_sim_score2)

    avg_score1 = sum(player1_total_scores) / simulations
    avg_score2 = sum(player2_total_scores) / simulations

    return avg_score1, avg_score2, player1_total_scores, player2_total_scores


def simulate_and_find_best_sequences(w1, w2, simulations=10000):

    base_seq1 = create_initial_sequence(w1)
    base_seq2 = create_initial_sequence(w2)

    assert len(base_seq1) == len(base_seq2)

    n_rounds = len(base_seq1)

    max_score_p1 = float('-inf')
    max_score_p2 = float('-inf')

    seq1_frequencies = {}
    seq2_frequencies = {}

    for _ in range(simulations):

        seq1 = base_seq1.copy()
        seq2 = base_seq2.copy()
        random.shuffle(seq1)
        random.shuffle(seq2)

        t_seq1 = tuple(seq1)
        t_seq2 = tuple(seq2)

        seq1_frequencies[t_seq1] = seq1_frequencies.get(t_seq1, 0) + 1
        seq2_frequencies[t_seq2] = seq2_frequencies.get(t_seq2, 0) + 1

        current_sim_score1 = 0
        current_sim_score2 = 0

        for i in range(n_rounds):
            s1, s2 = evaluate_round(seq1[i], seq2[i])
            current_sim_score1 += s1
            current_sim_score2 += s2

        if current_sim_score1 > max_score_p1:
            max_score_p1 = current_sim_score1
            best_seqs_p1 = {t_seq1}
        elif current_sim_score1 == max_score_p1:
            best_seqs_p1.add(t_seq1)

        if current_sim_score2 > max_score_p2:
            max_score_p2 = current_sim_score2
            best_seqs_p2 = {t_seq2}
        elif current_sim_score2 == max_score_p2:
            best_seqs_p2.add(t_seq2)

    best_seq_p1_example = list(best_seqs_p1)[0]
    freq_best_p1 = seq1_frequencies[best_seq_p1_example]

    best_seq_p2_example = list(best_seqs_p2)[0]
    freq_best_p2 = seq2_frequencies[best_seq_p2_example]

    return {
        "p1_max_score": max_score_p1,
        "p1_best_seq": best_seq_p1_example,
        "p1_best_seq_freq": freq_best_p1,
        "p2_max_score": max_score_p2,
        "p2_best_seq": best_seq_p2_example,
        "p2_best_seq_freq": freq_best_p2
    }


def analyze_score_distributions(p1_scores, p2_scores):

    p1_std_dev = statistics.stdev(p1_scores)
    p2_std_dev = statistics.stdev(p2_scores)

    print(f"Player 1 Standard Deviation: {p1_std_dev:.2f}")
    print(f"Player 2 Standard Deviation: {p2_std_dev:.2f}")

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(p1_scores, bins=20, color='skyblue', edgecolor='black')
    plt.title('Player 1: Score Distribution')
    plt.xlabel('Score')
    plt.ylabel('Frequency (Number of Simulations)')
    plt.grid(axis='y', alpha=0.75)

    plt.subplot(1, 2, 2)
    plt.hist(p2_scores, bins=20, color='salmon', edgecolor='black')
    plt.title('Player 2: Score Distribution')
    plt.xlabel('Score')
    plt.ylabel('Frequency (Number of Simulations)')
    plt.grid(axis='y', alpha=0.75)

    plt.tight_layout()
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/score_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()

    return p1_std_dev, p2_std_dev


def compare_best_sequences(best_seq_p1, best_seq_p2):

    score1 = 0
    score2 = 0
    n_rounds = len(best_seq_p1)

    for i in range(n_rounds):
        s1, s2 = evaluate_round(best_seq_p1[i], best_seq_p2[i])
        score1 += s1
        score2 += s2

    return score1, score2


def analyze_high_scoring_characteristics(best_sequence):

    r_count = best_sequence.count('R')
    p_count = best_sequence.count('P')
    s_count = best_sequence.count('S')

    streaks = 0
    for i in range(len(best_sequence)-1):
        if best_sequence[i] == best_sequence[i+1]:
            streaks += 1

    characteristics = {
        "counts": (r_count, p_count, s_count),
        "consecutive_streaks": streaks
    }
    return characteristics


def analyze_sensitivity(best_seq_p1, best_seq_p2):

    original_score1, _ = compare_best_sequences(best_seq_p1, best_seq_p2)
    sensitivity_scores = [original_score1]
    seq1_list = list(best_seq_p1)

    for i in range(len(seq1_list) - 1):

        modified_seq = seq1_list.copy()
        modified_seq[i], modified_seq[i+1] = modified_seq[i+1], modified_seq[i]
        new_score1, _ = compare_best_sequences(modified_seq, best_seq_p2)
        sensitivity_scores.append(new_score1)

    plt.figure(figsize=(10, 5))

    plt.plot(range(len(sensitivity_scores)), sensitivity_scores,
             marker='o', linestyle='-', color='purple', label='Score after swap')

    plt.axhline(y=original_score1, color='r',
                linestyle='--', label='Baseline Best Score')
    plt.axhline(y=original_score1, color='r',
                linestyle='--', label='Baseline Best Score')

    plt.title("Sensitivity Analysis: Player 1 Score Fluctuations")
    plt.xlabel(
        "Modification (0 = No Swap, 1 = Swap Pos 0&1, 2 = Swap Pos 1&2, etc.)")
    plt.ylabel("Player 1 Score")
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/sensitivity_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    return sensitivity_scores


def analyze_game_balance(p1_scores, simulations=10000):

    p1_wins = 0
    p2_wins = 0
    draws = 0

    for score in p1_scores:
        if score > 0:
            p1_wins += 1
        elif score < 0:
            p2_wins += 1
        else:
            draws += 1

    p1_win_rate = (p1_wins / simulations) * 100
    p2_win_rate = (p2_wins / simulations) * 100
    draw_rate = (draws / simulations) * 100

    print("--- Game Balance Analysis ---")
    print(f"Total Simulations: {simulations}")
    print(f"Player 1 Wins: {p1_wins} ({p1_win_rate:.2f}%)")
    print(f"Player 2 Wins: {p2_wins} ({p2_win_rate:.2f}%)")
    print(f"Draws (Equal Scores): {draws} ({draw_rate:.2f}%)")

    return p1_win_rate, p2_win_rate, draw_rate


if __name__ == "__main__":

    W1 = (10, 10, 10)
    W2 = (15, 5, 10)

    NUM_SIMULATIONS = 10000
    # 1
    print("Running simulations...")
    avg_p1, avg_p2, p1_scores, p2_scores = simulate_expected_scores(
        W1, W2, NUM_SIMULATIONS)
    print("\n--- Expected Scores ---")
    print(f"Player 1 Expected Score: {avg_p1:.2f}")
    print(f"Player 2 Expected Score: {avg_p2:.2f}")

    # 2
    print("Running sequence analysis...\n")
    results = simulate_and_find_best_sequences(W1, W2, NUM_SIMULATIONS)
    print("--- Best Sequences Analysis ---")
    print(f"Player 1 - Max Score Achieved: {results['p1_max_score']}")
    print(f"Player 1 - Best Sequence Example: {results['p1_best_seq']}")
    print(
        f"Player 1 - Times this sequence appeared: {results['p1_best_seq_freq']} times out of {NUM_SIMULATIONS}\n")

    print(f"Player 2 - Max Score Achieved: {results['p2_max_score']}")
    print(f"Player 2 - Best Sequence Example: {results['p2_best_seq']}")
    print(
        f"Player 2 - Times this sequence appeared: {results['p2_best_seq_freq']} times out of {NUM_SIMULATIONS}")
    # 3
    p1_std, p2_std = analyze_score_distributions(p1_scores, p2_scores)
    # 4
    p1_best = results['p1_best_seq']
    p2_best = results['p2_best_seq']

    head_to_head_score1, head_to_head_score2 = compare_best_sequences(
        p1_best, p2_best)
    print(
        f"Head-to-Head using Best Sequences -> Player 1: {head_to_head_score1}, Player 2: {head_to_head_score2}")

    chars_p1 = analyze_high_scoring_characteristics(p1_best)
    print(f"Player 1 Best Sequence Characteristics: {chars_p1}")
    # 5
    sensitivity_results = analyze_sensitivity(p1_best, p2_best)

    # 6
    analyze_game_balance(p1_scores, NUM_SIMULATIONS)
