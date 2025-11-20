import argparse
import time
import pickle
import pygame # <-- THÊM 1: Import pygame

from env.snake_env import SnakeGame
from env.snake_env import WHITE # <-- THÊM 2: Import hằng số WHITE

# Import tất cả các agent
from agents.q_learning_agent import QLearningAgent
from agents.sarsa_agent import SARSAAgent
from agents.mc_agent import MonteCarloAgent

def play(alg_name, model_path, speed=0.05):
    """
    Chạy và render game sử dụng model đã huấn luyện.
    """
    
    # 1. Khởi tạo môi trường (BẮT BUỘC render=True)
    env = SnakeGame(render=True)
    
    # 2. Khởi tạo agent (dựa trên thuật toán)
    if alg_name == 'q_learning':
        agent = QLearningAgent()
    elif alg_name == 'sarsa':
        agent = SARSAAgent()
    elif alg_name == 'mc':
        agent = MonteCarloAgent()
    else:
        raise ValueError(f"Thuật toán '{alg_name}' không được hỗ trợ.")

    # 3. Tải Q-table đã huấn luyện vào agent
    print(f"--- Đang tải model từ: {model_path} ---")
    try:
        agent.load_model(model_path)
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file model tại '{model_path}'")
        return
    except (pickle.UnpicklingError, EOFError):
        print(f"LỖI: File model bị hỏng hoặc không phải file pickle. Bạn có chọn nhầm file .npy không?")
        return

    # 4. Tắt khám phá
    agent.epsilon = 0
    print(f"--- Bắt đầu chơi (Epsilon = 0) ---")

    # 5. Vòng lặp của game
    state = env.reset()
    done = False
    total_score = 0

    while not done:
        # 1. Agent chọn hành động TỐT NHẤT (vì epsilon=0)
        action = agent.get_action(state)
        
        # 2. Môi trường thực thi
        next_state, reward, done, info = env.step(action)
        
        # 3. Cập nhật state
        state = next_state
        total_score = info['score']
        
        # 4. Chờ
        time.sleep(speed)
        
        if done:
            print(f"--- Game Over ---")
            print(f"Điểm cuối cùng: {total_score}")
            time.sleep(2) # Chờ 2 giây trước khi đóng

    # --- SỬA LỖI TẠI ĐÂY ---
    # Bây giờ 'WHITE' đã được định nghĩa
    if env.display: # Kiểm tra xem display đã được khởi tạo chưa
        env.display.fill(WHITE) 
    pygame.quit()
    # -------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xem Agent RL chơi Snake Game")
    
    parser.add_argument(
        "--alg", 
        type=str, 
        required=True, 
        choices=['q_learning', 'sarsa', 'mc'],
        help="Thuật toán của model (q_learning, sarsa, mc)."
    )
    
    parser.add_argument(
        "--model_path", 
        type=str, 
        required=True,
        help="Đường dẫn ĐẦY ĐỦ đến file model (.pkl) đã lưu."
    )

    parser.add_argument(
        "--speed", 
        type=float, 
        default=0.05,
        help="Thời gian chờ (giây) giữa mỗi bước (vd: 0.1 = chậm, 0.01 = nhanh)."
    )
    
    args = parser.parse_args()
    
    play(args.alg, args.model_path, args.speed)