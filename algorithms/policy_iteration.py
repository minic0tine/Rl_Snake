import numpy as np
from tqdm import trange 

class PolicyIteration:
    
    def __init__(self, env, gamma=0.9, theta=1e-6):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.n_states, self.n_actions, self.P, self.R, self.goal = env.get_mdp()
        self.V = np.zeros(self.n_states)
        self.policy = np.zeros(self.n_states, dtype=int) 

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

    def policy_evaluation(self):
        while True:
            delta = 0.0
            for s in range(self.n_states):
                if s == self.goal:
                    continue
                v_old = self.V[s]
                a = self.policy[s]
                new_v = 0.0
                for prob, next_s in self.P[s][a]:
                    reward = self.R[next_s]
                    new_v += prob * (reward + self.gamma * self.V[next_s])
                self.V[s] = new_v
                delta = max(delta, abs(v_old - self.V[s]))
            if delta < self.theta:
                break

    def policy_improvement(self):
        policy_stable = True
        for s in range(self.n_states):
            if s == self.goal:
                continue
            old_action = self.policy[s]
            action_values = np.zeros(self.n_actions)
            for a in range(self.n_actions):
                for prob, next_s in self.P[s][a]:
                    reward = self.R[next_s]
                    action_values[a] += prob * (reward + self.gamma * self.V[next_s])
            new_action = np.argmax(action_values)
            self.policy[s] = new_action
            if old_action != new_action:
                policy_stable = False
        return policy_stable

    def solve(self, max_iterations=100):

        print("Bắt đầu Policy Iteration...")
        history = [] 
        policy_stable = False

        for i in trange(max_iterations):
            self.policy_evaluation()
            
            policy_stable = self.policy_improvement()
            
            avg_return = self._run_simulation(self.policy)
            history.append(avg_return)
            
            if policy_stable:
                print(f"\nPolicy Iteration hội tụ sau {i+1} vòng lặp!")
                break
        
        if not policy_stable:
             print(f"\nPolicy Iteration đạt tối đa {max_iterations} vòng lặp.")
        
        return self.policy, self.V, history