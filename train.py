import argparse
import os
import numpy as np
from tqdm import tqdm 

from env.snake_env import SnakeGame
from env.gridworld_env import GridworldEnv 
from agents.q_learning_agent import QLearningAgent
from agents.sarsa_agent import SARSAAgent
from agents.mc_agent import MonteCarloAgent

DEFAULT_EPISODES = 50000 
DEFAULT_ALPHA = 0.1 
DEFAULT_GAMMA = 0.9 
DEFAULT_EPS_START = 1.0 
DEFAULT_EPS_DECAY = 0.99995 
DEFAULT_EPS_MIN = 0.01

def train(alg_name, env_name, num_episodes, alpha, gamma, eps_start, eps_decay, eps_min):
    
    print(f"--- Bắt đầu Huấn luyện: {alg_name} trên Môi trường: {env_name} ---")
    
    if env_name == 'snake':
        env = SnakeGame(render=False)
        num_actions = 3 
    elif env_name == 'gridworld':
        env = GridworldEnv()
        num_actions = env.n_actions 
    else:
        raise ValueError("Môi trường không rõ: --env snake hoặc --env gridworld")

    if alg_name == 'q_learning':
        agent = QLearningAgent(alpha=alpha, gamma=gamma, epsilon=eps_start,
                             epsilon_decay=eps_decay, epsilon_min=eps_min, 
                             num_actions=num_actions)
    elif alg_name == 'sarsa':
        agent = SARSAAgent(alpha=alpha, gamma=gamma, epsilon=eps_start,
                           epsilon_decay=eps_decay, epsilon_min=eps_min, 
                           num_actions=num_actions)
    elif alg_name == 'mc':
        agent = MonteCarloAgent(alpha=alpha, gamma=gamma, epsilon=eps_start,
                              epsilon_decay=eps_decay, epsilon_min=eps_min, 
                              num_actions=num_actions)
    else:
        raise ValueError(f"Thuật toán '{alg_name}' không được hỗ trợ.")

    print(f"Episodes: {num_episodes}, Alpha: {alpha}, Gamma: {gamma}, EpsDecay: {eps_decay}")
    
    hyper_str = (f"{env_name}_alpha_{alpha}_gamma_{gamma}_"
                 f"eps_start_{eps_start}_decay_{eps_decay}_eps_min_{eps_min}")
    
    model_dir = f"model_checkpoints/{alg_name}"
    history_dir = "training_history"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(history_dir, exist_ok=True)
    
    model_path = f"{model_dir}/model_{hyper_str}.pkl"
    history_path_scores = f"training_history/{alg_name}_{hyper_str}_scores.npy"
    
    history_path_success = f"training_history/{alg_name}_{hyper_str}_success.npy"
    all_scores = []
    all_successes = [] 

    for episode in tqdm(range(num_episodes)):
        state = env.reset()
        
        score = 0
        episode_return = 0.0
        done = False
        step_count = 0
        max_steps_per_episode = 100 if env_name == 'gridworld' else 2000
        
        action = 0
        if alg_name == 'sarsa':
            action = agent.get_action(state)

        if alg_name == 'mc':
            agent.episode_memory.clear()

        while not done:
            if alg_name != 'sarsa': 
                action = agent.get_action(state)
            
            next_state, reward, done, info = env.step(action)
            episode_return += reward
            
            if env_name == 'snake':
                score = info.get('score', 0) 

            if alg_name == 'q_learning':
                agent.learn(state, action, reward, next_state, done)
            elif alg_name == 'sarsa':
                next_action = agent.get_action(next_state) 
                agent.learn(state, action, reward, next_state, next_action, done)
                action = next_action 
            elif alg_name == 'mc':
                agent.store_step(state, action, reward)

            state = next_state 
            
            step_count += 1
            if step_count >= max_steps_per_episode:
                done = True 

        if env_name == 'snake':
            all_scores.append(score)
        else: 
            all_scores.append(episode_return)
            
            is_success = (state == env.goal_state)
            all_successes.append(1 if is_success else 0)
            
        if alg_name == 'mc':
            agent.learn()
            
        agent.decay_epsilon()
        

    print("\n--- Huấn luyện Hoàn tất ---")
    agent.save_model(model_path)
    print(f"Model đã lưu tại: {model_path}")
    
    np.save(history_path_scores, np.array(all_scores))
    print(f"Lịch sử huấn luyện (Scores) đã lưu tại: {history_path_scores}")
    
    if env_name == 'gridworld':
        np.save(history_path_success, np.array(all_successes))
        print(f"Lịch sử thành công (Success) đã lưu tại: {history_path_success}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện Agent RL")
    parser.add_argument("--alg", type=str, required=True, 
                        choices=['q_learning', 'sarsa', 'mc'])
    parser.add_argument(
        "--env", type=str, default='snake', choices=['snake', 'gridworld'],
        help="Môi trường để huấn luyện."
    )
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--eps_start", type=float, default=DEFAULT_EPS_START)
    parser.add_argument("--eps_decay", type=float, default=DEFAULT_EPS_DECAY)
    parser.add_argument("--eps_min", type=float, default=DEFAULT_EPS_MIN)
    
    args = parser.parse_args()
    
    train(args.alg, args.env, args.episodes, args.alpha, args.gamma, 
          args.eps_start, args.eps_decay, args.eps_min)