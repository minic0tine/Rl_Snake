import numpy as np
import random
from .base_agent import BaseAgent
import pickle

class MonteCarloAgent(BaseAgent):
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0, 
                 epsilon_decay=0.995, epsilon_min=0.01, num_actions=3):
        super().__init__()
        
        self.q_table = {} 
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.num_actions = num_actions
        self.episode_memory = [] 

    def _get_hashable_key(self, state):
        if isinstance(state, list):
            return tuple(state)
        return state

    def _get_or_create_q_values(self, state_key):
        if state_key not in self.q_table:
            self.q_table[state_key] = [0.0] * self.num_actions
        return self.q_table[state_key]

    def get_action(self, state):
        state_key = self._get_hashable_key(state)
        q_values = self._get_or_create_q_values(state_key)
        
        if random.uniform(0, 1) < self.epsilon:
            return random.choice(range(self.num_actions))
        else:
            return np.argmax(q_values)

    def store_step(self, state, action, reward):
        self.episode_memory.append((state, action, reward))

    def learn(self):
        G = 0.0 
        visited_sa_pairs = set()

        for state, action, reward in reversed(self.episode_memory):
            G = self.gamma * G + reward
            
            state_key = self._get_hashable_key(state)
            
            if (state_key, action) not in visited_sa_pairs:
                visited_sa_pairs.add((state_key, action))
                
                q_values = self._get_or_create_q_values(state_key)
                old_q = q_values[action]
                
                new_q = old_q + self.alpha * (G - old_q)
                self.q_table[state_key][action] = new_q 

        self.episode_memory.clear()

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_model(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self.q_table, f)

    def load_model(self, filepath):
        with open(filepath, 'rb') as f:
            self.q_table = pickle.load(f)