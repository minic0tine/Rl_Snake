import numpy as np

class GridworldEnv:
    def __init__(self, size=10, stochastic=False):
        self.size = size
        self.n_states = size * size
        self.n_actions = 4  
        
        self.start_state = 0  
        self.goal_state = size * size - 1 
        
        self.obstacles = set()
        for r in range(3, 7):
            self.obstacles.add(self._xy_to_state(3, r))
            self.obstacles.add(self._xy_to_state(5, r))
        self.obstacles.add(self._xy_to_state(4, 6))
        
        self.stochastic = stochastic
        
        self.P = self._build_transition_model()
        self.R = self._build_reward_model()
        
        self.current_state = self.start_state

    def _state_to_xy(self, state):
        x = state % self.size
        y = state // self.size
        return x, y

    def _xy_to_state(self, x, y):
        if x < 0 or x >= self.size or y < 0 or y >= self.size:
            return -1 
        return y * self.size + x

    def _build_transition_model(self):
        P = {s: {a: [] for a in range(self.n_actions)} for s in range(self.n_states)}
        
        for s in range(self.n_states):
            x, y = self._state_to_xy(s)
            
            if s == self.goal_state or s in self.obstacles:
                for a in range(self.n_actions):
                    P[s][a] = [(1.0, s)]
                continue

            possible_next_coords = {
                0: (x, y + 1), 
                1: (x, y - 1), 
                2: (x - 1, y),
                3: (x + 1, y)  
            }

            for a in range(self.n_actions):
                next_x, next_y = possible_next_coords[a]
                next_s = self._xy_to_state(next_x, next_y)
                
                if next_s == -1 or next_s in self.obstacles:
                    next_s = s 
                
                if not self.stochastic:
                    P[s][a] = [(1.0, next_s)]
                else:
                    P[s][a] = [(1.0, next_s)] 

        return P

    def _build_reward_model(self):
        R = np.full(self.n_states, -0.1) 
        R[self.goal_state] = 10.0
        for s in self.obstacles:
            R[s] = -10.0
        return R

    def get_mdp(self):
        
        return self.n_states, self.n_actions, self.P, self.R, self.goal_state

    def reset(self):
     
        self.current_state = self.start_state
        return self.current_state

    def step(self, action):
 
        if self.current_state == self.goal_state:
          
            return self.current_state, 0, True, {}
            
        prob, next_s = self.P[self.current_state][action][0]
        
        reward = self.R[next_s]
        
        done = (next_s == self.goal_state)
        
        self.current_state = next_s
        
        return next_s, reward, done, {}