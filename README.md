# Snake Reinforcement Learning

Five classical reinforcement learning algorithms, written from scratch in Python and compared on two small environments: a Pygame Snake game and a 10×10 Gridworld maze.

| Algorithm | Type | Snake | Gridworld |
| :--- | :--- | :---: | :---: |
| Q-Learning | Model-free, off-policy | ✓ | ✓ |
| SARSA | Model-free, on-policy | ✓ | ✓ |
| Monte Carlo control | Model-free, episodic | ✓ | ✓ |
| Value Iteration | Model-based | | ✓ |
| Policy Iteration | Model-based | | ✓ |

## Quick start

```bash
git clone https://github.com/minic0tine/Rl_Snake.git
cd Rl_Snake
pip install -r requirements.txt
```

Train an agent, then watch it play:

```bash
python train.py --alg q_learning
python play.py --alg q_learning --model_path "model_checkpoints/q_learning/model_snake_alpha_0.1_gamma_0.9_eps_start_1.0_decay_0.99995_eps_min_0.01.pkl"
```

Trained models are not included in the repository, so run `train.py` first. It prints the path of the model it saves.

## Usage

**Model-free training** (`q_learning`, `sarsa`, `mc`):

```bash
python train.py --alg sarsa --env gridworld --gamma 0.99
```

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--env` | `snake` | `snake` or `gridworld` |
| `--episodes` | `50000` | Number of training episodes |
| `--alpha` | `0.1` | Learning rate |
| `--gamma` | `0.9` | Discount factor |
| `--eps_start`, `--eps_decay`, `--eps_min` | `1.0`, `0.99995`, `0.01` | Exploration schedule |

**Model-based planning** (`value_iteration`, `policy_iteration`), Gridworld only:

```bash
python solve_gridworld.py --alg value_iteration --gamma 0.99
```

**Manual play:** `python env/snake_env.py`, using the arrow keys (left and right turn the snake).

Models are saved to `model_checkpoints/` and score histories to `training_history/`.

## Environments

**Snake:** a 16×12 grid.

- **State:** distance to the food (x, y), current direction (4 flags), and danger straight ahead, left and right (3 flags)
- **Actions:** go straight, turn right, turn left
- **Rewards:** +10 for food, −10 for a collision, 0 otherwise

**Gridworld:** a deterministic 10×10 maze with a U-shaped wall. The agent starts in one corner and the goal is the opposite corner.

- **Actions:** four directions
- **Rewards:** +10 for the goal, −0.1 for every other step

## Results on Gridworld

Settings: γ = 0.99, and α = 0.1 for the model-free agents. Model-free figures are averages over the last 1,000 training episodes, taken from the saved output of `visualize.ipynb`.

| Algorithm | Average return | Success rate |
| :--- | :---: | :---: |
| Policy Iteration | 8.30 | 100% |
| Value Iteration | 8.30 | 100% |
| SARSA | 8.14 | 100% |
| Q-Learning | 8.13 | 100% |
| Monte Carlo | −9.93 | 0% |

Monte Carlo did not learn to reach the goal within the 100-step episode limit. Learning curves, hyperparameter sensitivity plots and the policy map are in the notebook.

## Project structure

```text
├── agents/              # Q-Learning, SARSA, Monte Carlo
├── algorithms/          # Value Iteration, Policy Iteration
├── env/                 # Snake and Gridworld environments
├── utils/               # Plotting helper
├── train.py             # Train a model-free agent
├── solve_gridworld.py   # Run a model-based algorithm
├── play.py              # Watch a trained Snake agent
└── visualize.ipynb      # Analysis and charts
```

The notebook reads files from earlier training runs, whose names differ slightly from those `train.py` writes now. Update the paths in its cells before re-running it.
