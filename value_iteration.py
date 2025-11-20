import numpy as np
from tqdm import trange 

class ValueIteration:
    
    def __init__(self, env, gamma=0.9, theta=1e-6):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.n_states, self.n_actions, self.P, self.R, self.goal = env.get_mdp()
        self.V = np.zeros(self.n_states)

    def _run_simulation(self, policy, n_episodes=50, max_steps=100):
        returns = []
        for _ in range(n_episodes):
            state = self.env.reset()
            episode_return = 0.0
            for _ in range(max_steps):
                action = policy[state]
                next_state, reward, done, _ = self.env.step(action)
                episode_return += reward
                state = next_state
                if done:
                    break
            returns.append(episode_return)
        return np.mean(returns)

    def solve(self, max_iterations=1000):
        print("Bắt đầu Value Iteration...")
        history = [] 

        for i in trange(max_iterations):
            delta = 0.0 
            
            for s in range(self.n_states):
                if s == self.goal:
                    continue 

                v_old = self.V[s]
                
                action_values = np.zeros(self.n_actions)
                for a in range(self.n_actions):
                    for prob, next_s in self.P[s][a]:
                        reward = self.R[next_s] 
                        action_values[a] += prob * (reward + self.gamma * self.V[next_s])
                
                self.V[s] = np.max(action_values)
                delta = max(delta, abs(v_old - self.V[s]))
         
            current_policy = self.extract_policy()
            avg_return = self._run_simulation(current_policy)
            history.append(avg_return)

            if delta < self.theta:
                print(f"\nValue Iteration hội tụ sau {i+1} vòng lặp! Delta = {delta}")
                break
        
        if i == max_iterations - 1:
             print(f"\nValue Iteration đạt tối đa {max_iterations} vòng lặp.")
                
        return self.V, current_policy, history

    def extract_policy(self):
        policy = np.zeros(self.n_states, dtype=int)
        for s in range(self.n_states):
            if s == self.goal:
                continue
            action_values = np.zeros(self.n_actions)
            for a in range(self.n_actions):
                for prob, next_s in self.P[s][a]:
                    reward = self.R[next_s]
                    action_values[a] += prob * (reward + self.gamma * self.V[next_s])
            policy[s] = np.argmax(action_values)
        return policy