"""
train_agent.py

Q-learning training script tailored to your Chapter Four:
- 10 explicit patient states (named)
- Reward matrix taken from Section 4.2.2
- Q-table training (tabular Q-learning)
- Saves final Q-table to CSV, policy to text, and reward-curve to PNG
- Includes clear inline comments for use in your report
"""

# IMPORTS 
import numpy as np
import random
import matplotlib.pyplot as plt
import os
import gymnasium as gym


# CUSTOM ENVIRONMENT
class HealthEnv:
    """
    Simple custom environment representing the 10 patient states described in Chapter Four.
    This class uses integer states 0..9 and a reward lookup (reward_matrix) that comes from
    Section 4.2.2 Reward Structure.
    """

    def __init__(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Action definitions (0,1,2) match your report
        self.action_meaning = {
            0: "Do nothing",
            1: "Observe Lifestyle",
            2: "Seek Medical Attention"
        }

        # Exact 10 states from your Chapter Four (as requested) 
        self.states = [
            "Normal_BP",                 # 0
            "Elevated_BP",               # 1
            "Stage1_Hypertension",       # 2
            "Stage2_Hypertension",       # 3
            "Hypertensive_Crisis",       # 4
            "Post_Medication_Stable",    # 5
            "Lifestyle_Improvement",     # 6
            "Medication_Non_Compliance", # 7
            "Complication_Developed",    # 8
            "Recovered"                  # 9
        ]

        # Map each precise state to a stage category for applying reward_matrix
        # (Healthy / Moderate / Critical) — matches section 4.2.2 design
        self.state_stage_map = [
            "Healthy",   # Normal_BP
            "Moderate",  # Elevated_BP
            "Moderate",  # Stage1_Hypertension
            "Critical",  # Stage2_Hypertension
            "Critical",  # Hypertensive_Crisis
            "Healthy",   # Post_Medication_Stable
            "Healthy",   # Lifestyle_Improvement
            "Moderate",  # Medication_Non_Compliance
            "Critical",  # Complication_Developed
            "Healthy"    # Recovered
        ]

        # Reward matrix from section 4.2.2 (rows: stage, cols: actions 0,1,2)
        self.reward_matrix = {
            "Healthy":  [10, 3, 1],
            "Moderate": [2, 8, 5],
            "Critical": [0, 3, 9]
        }

        self.n_states = len(self.states)
        self.n_actions = len(self.action_meaning)
        self.state = None

    def reset(self):
        """Reset environment by selecting a random initial patient state (0..9)."""
        self.state = random.randint(0, self.n_states - 1)
        return self.state

    def step(self, action):
        """
        Apply action to environment and return (next_state, reward, done, info).
        For this simulation we use a simple random transition model:
        next_state is randomly sampled from 0..9 
        """
        # Determine stage (Healthy/Moderate/Critical) for current state
        stage = self.state_stage_map[self.state]
        # Lookup reward for the action taken at this stage
        reward = self.reward_matrix[stage][action]

        # Simulate next state (random for now — replace with realistic transition model if available)
        next_state = random.randint(0, self.n_states - 1)

        # Termination: this env does not have episode termination by default.
        # You can set done = True if you want to end episodes on 'Recovered' or similar.
        done = False
        info = {}

        # Update the internal state
        self.state = next_state

        return next_state, reward, done, info

    def render_state(self, state_index):
        """Return human readable description for a state index."""
        return self.states[state_index]

# TRAINING SCRIPT 
def train_q_learning(save_dir="results", seed=42):
    # Reproducibility
    random.seed(seed)
    np.random.seed(seed)

    # Create result folder
    os.makedirs(save_dir, exist_ok=True)

    # Initialize environment
    env = HealthEnv(seed=seed)

    # Initialize Q-table to zeros: shape (num_states x num_actions)
    q_table = np.zeros((env.n_states, env.n_actions))

    # Hyperparameters (from your Chapter Four)
    alpha = 0.5            # learning rate
    gamma = 0.9            # discount factor
    epsilon = 1.0          # initial exploration probability
    min_epsilon = 0.1      # floor for epsilon
    decay_rate = 0.01      # exponential decay rate for epsilon
    episodes = 1000       # number of episodes to train
    max_steps = 100     # max steps per episode
    # Storage for plotting & reporting
    rewards_per_episode = []

    # Training loop
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        for step in range(max_steps):
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randint(0, env.n_actions - 1)  # explore
            else:
                action = int(np.argmax(q_table[state]))

            # Take action and observe
            next_state, reward, done, _ = env.step(action)

            # Q-learning update (tabular)
            old_value = q_table[state, action]
            next_max = np.max(q_table[next_state])
            new_value = old_value + alpha * (reward + gamma * next_max - old_value)
            q_table[state, action] = new_value

            # Bookkeeping
            total_reward += reward
            state = next_state

            if done:
                break

        # Decay epsilon (ensures exploration -> exploitation)
        epsilon = max(min_epsilon, epsilon * np.exp(-decay_rate * ep))
        rewards_per_episode.append(total_reward)

        # Progress printout every 100 episodes
        if (ep + 1) % 100 == 0 or ep == 0:
            print(f"Episode {ep+1}/{episodes}  -  Total reward: {total_reward:.1f}  -  Epsilon: {epsilon:.3f}")

    # After training: save Q-table, policy and plot
    q_table_path = os.path.join(save_dir, "q_table.csv")
    np.savetxt(q_table_path, q_table, delimiter=",", fmt="%.4f")
    print(f"\nSaved Q-table to {q_table_path}")

    # Extract learned policy (best action index per state)
    policy = np.argmax(q_table, axis=1)
    policy_path = os.path.join(save_dir, "policy.txt")
    with open(policy_path, "w") as f:
        f.write("StateIndex,StateName,BestActionIndex,BestActionName\n")
        for i, a in enumerate(policy):
            f.write(f"{i},{env.states[i]},{a},{env.action_meaning[a]}\n")
    print(f"Saved learned policy to {policy_path}")

    # Save rewards plot
    plt.figure(figsize=(8,4))
    plt.plot(rewards_per_episode, label="Total reward per episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Q-learning Training (Reward per Episode)")
    plt.grid(True)
    plt.legend()
    plot_path = os.path.join(save_dir, "training_rewards.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"Saved training reward plot to {plot_path}")
    plt.show()

    # Print final Q-table with readable state/action labels
    print("\nFinal Q-table (rows=state index & name, cols=actions [Do nothing, Observe Lifestyle, Seek Medical Attention]):")
    for i, row in enumerate(q_table):
        print(f"State {i} ({env.states[i]}): {row}")

    print("\nLearned policy (best action per state):")
    for i, a in enumerate(policy):
        print(f"State {i} ({env.states[i]}) => Action {a}: {env.action_meaning[a]}")

    return q_table, policy, rewards_per_episode

# IF RUN AS SCRIPT 
if __name__ == "__main__":
    q_table, policy, rewards = train_q_learning(save_dir="results", seed=42)
