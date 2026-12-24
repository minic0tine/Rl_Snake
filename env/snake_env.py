import pygame
import random
from collections import namedtuple

pygame.init()
pygame.font.init()

WIDTH = 320
HEIGHT = 240
GRID_SIZE = 20

WHITE = (255, 255, 255)
GREY = (50, 50, 50)
PINK = (255, 105, 180)
BLACK = (0, 0, 0)

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

class SnakeGame:
    def __init__(self, render=False):
        self.grid_width = WIDTH // GRID_SIZE
        self.grid_height = HEIGHT // GRID_SIZE
        self.render_mode = render

        self.display = None
        self.clock = None
        self.font = None

        if self.render_mode:
            self.display = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption('Snake Game - RL')
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 25)
        
        self.snake = []
        self.direction = 0
        self.food = []
        self.score = 0
        self.head = []

        self.reset()

    def reset(self):
        self.snake = [[WIDTH // 2, HEIGHT // 2]]
        self.direction = UP
        self.head = self.snake[0]
        self.score = 0
        self.spawn_food()
        
        return self._get_state()

    def spawn_food(self):
        while True:
            self.food = [
                random.randrange(0, WIDTH, GRID_SIZE),
                random.randrange(0, HEIGHT, GRID_SIZE)
            ]
            if self.food not in self.snake:
                break

    def step(self, action):
        if self.render_mode:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()

        self._move(action)
        self.snake.insert(0, list(self.head))

        reward = 0
        done = False

        if self._is_collision():
            done = True
            reward = -10.0
            info = {'score': self.score}
            return self._get_state(), reward, done, info

        if self.head == self.food:
            self.score += 1
            reward = 10.0
            self.spawn_food()
        else:
            self.snake.pop()

        if self.render_mode:
            self._update_ui()
            self.clock.tick(20)

        next_state = self._get_state()
        info = {'score': self.score}
        
        return next_state, reward, done, info

    def _update_ui(self):
        self.display.fill(WHITE)
        
        for segment in self.snake:
            pygame.draw.rect(self.display, GREY, pygame.Rect(segment[0], segment[1], GRID_SIZE, GRID_SIZE))
        
        pygame.draw.rect(self.display, PINK, pygame.Rect(self.food[0], self.food[1], GRID_SIZE, GRID_SIZE))

        text = self.font.render(f"Score: {self.score}", True, BLACK)
        self.display.blit(text, [5, 5])
        
        pygame.display.flip()

    def _move(self, action):
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4

        x, y = self.head
        if self.direction == UP:
            y -= GRID_SIZE
        elif self.direction == RIGHT:
            x += GRID_SIZE
        elif self.direction == DOWN:
            y += GRID_SIZE
        elif self.direction == LEFT:
            x -= GRID_SIZE
            
        self.head = [x, y]

    def _is_collision(self):
        if (self.head[0] < 0 or self.head[0] >= WIDTH or
            self.head[1] < 0 or self.head[1] >= HEIGHT):
            return True
        if self.head in self.snake[1:]:
            return True
        
        return False

    def _get_state(self):
        head_x, head_y = self.head
        food_x, food_y = self.food

        delta_x = (food_x - head_x) // GRID_SIZE
        delta_y = (food_y - head_y) // GRID_SIZE
        
        dir_up = int(self.direction == UP)
        dir_down = int(self.direction == DOWN)
        dir_left = int(self.direction == LEFT)
        dir_right = int(self.direction == RIGHT)

        danger_straight = self._danger_straight()
        danger_left = self._danger_left()
        danger_right = self._danger_right()

        state = [
            delta_x, delta_y,
            dir_up, dir_down, dir_left, dir_right,
            danger_straight, danger_left, danger_right
        ]
        
        return state

    def _danger_straight(self):
        x, y = self.head
        if self.direction == UP:
            y -= GRID_SIZE
        elif self.direction == RIGHT:
            x += GRID_SIZE
        elif self.direction == DOWN:
            y += GRID_SIZE
        elif self.direction == LEFT:
            x -= GRID_SIZE
        return int([x, y] in self.snake or x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT)

    def _danger_left(self):
        new_direction = (self.direction - 1) % 4
        return self._check_danger(new_direction)

    def _danger_right(self):
        new_direction = (self.direction + 1) % 4
        return self._check_danger(new_direction)

    def _check_danger(self, direction):
        x, y = self.head
        if direction == UP:
            y -= GRID_SIZE
        elif direction == RIGHT:
            x += GRID_SIZE
        elif direction == DOWN:
            y += GRID_SIZE
        elif direction == LEFT:
            x -= GRID_SIZE
        return int([x, y] in self.snake or x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT)


if __name__ == '__main__':
    env = SnakeGame(render=True)
    state = env.reset()
    
    total_reward = 0
    done = False
    
    action = 0
    
    print("Test môi trường bằng tay:")
    print("Mũi tên LÊN: Đi thẳng")
    print("Mũi tên TRÁI: Rẽ trái")
    print("Mũi tên PHẢI: Rẽ phải")
    print("-------------------------")

    while not done:
        action = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    action = 2
                elif event.key == pygame.K_RIGHT:
                    action = 1
                elif event.key == pygame.K_UP:
                    action = 0
        
        next_state, reward, done, info = env.step(action)
        
        total_reward += reward
        
        if done:
            print(f"Game Over! Điểm cuối cùng: {info['score']}")
            print(f"Tổng phần thưởng: {total_reward}")
            break

    pygame.quit()