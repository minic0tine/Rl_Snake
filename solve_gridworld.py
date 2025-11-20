import argparse
import os
import numpy as np
import pickle 
from tqdm import tqdm 

from env.gridworld_env import GridworldEnv
from algorithms.value_iteration import ValueIteration
from algorithms.policy_iteration import PolicyIteration

DEFAULT_GAMMA = 0.9
DEFAULT_THETA = 1e-6 

def solve(alg_name, gamma, theta):
    env = GridworldEnv()
    
    V = None      
    policy = None 
    history = None 

    print(f"--- Bắt đầu Giải: {alg_name} ---")
    print(f"Môi trường: Gridworld 10x10")
    print(f"Gamma: {gamma}, Theta: {theta}")

    if alg_name == 'value_iteration':
        solver = ValueIteration(env, gamma=gamma, theta=theta)
        V, policy, history = solver.solve()
        
    elif alg_name == 'policy_iteration':
        solver = PolicyIteration(env, gamma=gamma, theta=theta)
        policy, V, history = solver.solve()
        
    else:
        raise ValueError(f"Thuật toán '{alg_name}' không được hỗ trợ.")

    print("--- Giải Hoàn tất ---")
    
    final_avg_return = history[-1] if history else np.nan
    print(f"Final Average Return: {final_avg_return:.4f}")

    print("Bắt đầu mô phỏng cuối cùng để tính Success Rate...")
    n_sim_episodes = 10000 
    max_steps_per_ep = 100 
    all_returns_final = []
    all_successes_final = [] 

    for _ in tqdm(range(n_sim_episodes)):
        state = env.reset()
        episode_return = 0.0
        
        for _ in range(max_steps_per_ep):
            action = policy[state]
            next_state, reward, done, _ = env.step(action)
            episode_return += reward
            state = next_state
            if done:
                break
        
        all_returns_final.append(episode_return)
        
        is_success = (state == env.goal_state)
        all_successes_final.append(1 if is_success else 0)

    final_success_rate = np.mean(all_successes_final)
    print(f"Final Success Rate (sau {n_sim_episodes} mô phỏng): {final_success_rate:.4f}")

    model_dir = f"model_checkpoints/{alg_name}"
    history_dir = "training_history" 
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(history_dir, exist_ok=True)
    
    model_path = f"{model_dir}/model_gamma_{gamma}.pkl"
    history_path = f"training_history/{alg_name}_gamma_{gamma}_history.npy"

    results = {
        'V': V,
        'policy': policy,
        'grid_size': env.size,
        'final_avg_return': final_avg_return, 
        'final_success_rate': final_success_rate 
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Kết quả cuối (.pkl) đã lưu tại: {model_path}")

    np.save(history_path, np.array(history))
    print(f"Lịch sử học (.npy) đã lưu tại: {history_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Giải Mê cung Gridworld bằng Model-Based RL")
    parser.add_argument(
        "--alg", type=str, required=True, 
        choices=['value_iteration', 'policy_iteration'],
        help="Thuật toán để sử dụng."
    )
    parser.add_argument(
        "--gamma", type=float, default=DEFAULT_GAMMA,
        help="Hệ số chiết khấu (gamma)."
    )
    parser.add_argument(
        "--theta", type=float, default=DEFAULT_THETA,
        help="Ngưỡng hội tụ (theta)."
    )
    
    args = parser.parse_args()
    
    solve(args.alg, args.gamma, args.theta)