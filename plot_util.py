import matplotlib.pyplot as plt
import numpy as np

def plot_scores(score_history, history_path=None, plot_path=None):
    if history_path:
        score_history = np.load(history_path)

    plt.figure(figsize=(12, 6))
    plt.title('Lịch sử Huấn luyện - Điểm số qua các Episode')
    plt.xlabel('Episode')
    plt.ylabel('Score')

    plt.plot(score_history, label='Điểm (Raw)', alpha=0.3, color='blue')

    window_size = 100
    if len(score_history) >= window_size:
        moving_avg = np.convolve(score_history, np.ones(window_size)/window_size, mode='valid')
        x_axis_avg = np.arange(window_size - 1, len(score_history))
        plt.plot(x_axis_avg, moving_avg, label=f'Trung bình trượt ({window_size} episodes)', color='red', linewidth=2)

    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    if plot_path:
        plt.savefig(plot_path) 
        print(f"Biểu đồ đã lưu tại {plot_path}")
        
    plt.show()