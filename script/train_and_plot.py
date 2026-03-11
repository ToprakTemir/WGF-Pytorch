import subprocess
import wandb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===========================
# 1. EXPERIMENT CONFIGURATION
# ===========================
CONFIG_DIR = "cfg/gym/scratch/hopper-v2"
CONFIG_NAMES = ["wpo_mlp"]
SEEDS = [42]  # The seeds you want to run
log_alphas = [-10, -6, -4, -2, -1, 0]  # Different alpha values to sweep over
WANDB_PROJECT = "baseline-wpo-search-for-non-crashing-alpha"  # Your WandB project name
WANDB_ENTITY = "topraktemir"  # Your WandB username/entity
GROUP_NAME = "topraktemir_team"  # A unique tag to group these runs together

# The exact name of the metric logged to WandB you want to plot (e.g., 'eval/mean_reward', 'rollout/return')
METRIC_NAME = "eval/mean_reward"
STEP_NAME = "global_step"


# ===========================
# 2. EXECUTION ENGINE
# ===========================
def run_experiments():
    print(f"🚀 Starting execution of {len(CONFIG_NAMES) * len(SEEDS)} total runs...")

    for config in CONFIG_NAMES:
        for seed in SEEDS:
            print(f"--> Running Config: {config} | Seed: {seed}")

            for log_alpha in log_alphas:
                print(f"    - Sweeping log_alpha: {log_alpha}")

                # We use Hydra's command line override syntax to set the seed.
                # This is safer and cleaner than editing the YAML file on disk.
                cmd = [
                    "python", "script/run.py",
                    f"--config-name={config}",
                    f"--config-dir={CONFIG_DIR}",
                    f"++seed={seed}",  # Overriding seed
                    f"++init_log_alpha_mean={log_alpha}",
                    f"++init_log_alpha_std={log_alpha}",
                ]

                try:
                    # check=True will raise an error if the script fails
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError as e:
                    print(f"!! Error running {config} with seed {seed}: {e}")


# ===========================
# 3. PLOTTING ENGINE
# ===========================
def fetch_and_plot():
    print("DOWNLOAD: Fetching run data from WandB API...")
    api = wandb.Api()

    # Fetch runs belonging to our specific group
    runs = api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"group": GROUP_NAME})

    if not runs:
        print("No runs found. Did you set the WANDB_ENTITY and PROJECT correctly?")
        return

    # Organize data: { "config_name": [dataframe_seed1, dataframe_seed2, ...] }
    data_store = {name: [] for name in CONFIG_NAMES}

    for run in runs:
        # We assume the config name is stored in the wandb config or we infer it from the run name
        # Here we try to match the run's config name to our list
        # You might need to adjust 'run.config.get("name")' based on how your script saves it
        run_config_name = run.config.get("name") or run.name

        # Simple heuristic to match run to config list if exact name isn't found
        matched_config = next((c for c in CONFIG_NAMES if c in run_config_name), None)

        if matched_config:
            # Fetch history, sampling to keep it lightweight (samples=1000)
            hist = run.history(keys=[STEP_NAME, METRIC_NAME], samples=1000)
            data_store[matched_config].append(hist)

    # Plotting
    print("PLOTTING: Generating comparison plot...")
    sns.set_theme(style="whitegrid")  # Beautiful default style
    plt.figure(figsize=(10, 6))

    colors = sns.color_palette("husl", len(CONFIG_NAMES))

    for idx, config in enumerate(CONFIG_NAMES):
        dfs = data_store[config]
        if not dfs:
            print(f"Warning: No data found for {config}")
            continue

        # 1. Interpolate all seeds to a common step axis to average them
        # Find the min and max steps across seeds
        all_steps = sorted(set(pd.concat([df[STEP_NAME] for df in dfs])))

        interpolated_rewards = []
        for df in dfs:
            # Sort by step to ensure interpolation works
            df = df.sort_values(STEP_NAME)
            # Interpolate this seed's rewards onto the common step axis
            interp_reward = np.interp(all_steps, df[STEP_NAME], df[METRIC_NAME])
            interpolated_rewards.append(interp_reward)

        # Convert to numpy array: shape (num_seeds, num_steps)
        reward_matrix = np.array(interpolated_rewards)

        mean_reward = np.mean(reward_matrix, axis=0)
        min_reward = np.min(reward_matrix, axis=0)
        max_reward = np.max(reward_matrix, axis=0)
        # Alternatively for standard deviation:
        # std_reward = np.std(reward_matrix, axis=0)

        # Plot Mean
        plt.plot(all_steps, mean_reward, label=config, color=colors[idx], linewidth=2)

        # Plot Variance Cloud (Min/Max)
        plt.fill_between(all_steps, min_reward, max_reward, color=colors[idx], alpha=0.2)

    plt.title(f"Performance Comparison on Hopper-v2 ({len(SEEDS)} seeds)", fontsize=16)
    plt.xlabel("Environment Steps", fontsize=12)
    plt.ylabel("Average Reward", fontsize=12)
    plt.legend(title="Method", loc="best")
    plt.tight_layout()
    plt.savefig("comparison_plot.png", dpi=300)
    print("DONE: Plot saved to 'comparison_plot.png'")
    plt.show()


if __name__ == "__main__":
    # Uncomment the step you want to run:

    # Step 1: Run the trainings
    run_experiments()

    # Step 2: Plot the results (can be run separately later)
    # fetch_and_plot()