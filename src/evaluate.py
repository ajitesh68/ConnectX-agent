import os
import sys
import time
import numpy as np
from kaggle_environments import make

# Add the project root to python path for modular imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.agents.random_agent import random_agent
from src.agents.minimax_agent import minimax_agent
from src.agents.alphabeta_agent import alphabeta_agent

def run_tournament(agent1, agent1_name, agent2, agent2_name, num_episodes=30):
    print(f"\n--- Running Tournament: {agent1_name} vs {agent2_name} ({num_episodes} games) ---")
    
    env = make("connectx", debug=False)
    
    # Timing wrappers
    agent1_times = []
    agent2_times = []
    
    def timed_agent1(obs, config):
        t0 = time.perf_counter()
        action = agent1(obs, config)
        agent1_times.append(time.perf_counter() - t0)
        return action

    def timed_agent2(obs, config):
        t0 = time.perf_counter()
        action = agent2(obs, config)
        agent2_times.append(time.perf_counter() - t0)
        return action

    results = {agent1_name: 0, agent2_name: 0, "Draws": 0}
    
    for i in range(num_episodes):
        # Alternate who plays first to ensure fairness
        if i % 2 == 0:
            env.reset()
            states = env.run([timed_agent1, timed_agent2])
            # Check final rewards
            r1 = states[-1][0]['reward']
            r2 = states[-1][1]['reward']
            if r1 is None or r2 is None:
                results["Draws"] += 1
            elif r1 > r2:
                results[agent1_name] += 1
            elif r2 > r1:
                results[agent2_name] += 1
            else:
                results["Draws"] += 1
        else:
            env.reset()
            states = env.run([timed_agent2, timed_agent1])
            r2 = states[-1][0]['reward']
            r1 = states[-1][1]['reward']
            if r1 is None or r2 is None:
                results["Draws"] += 1
            elif r1 > r2:
                results[agent1_name] += 1
            elif r2 > r1:
                results[agent2_name] += 1
            else:
                results["Draws"] += 1

    # Calculate metrics
    a1_win_rate = (results[agent1_name] / num_episodes) * 100
    a2_win_rate = (results[agent2_name] / num_episodes) * 100
    draw_rate = (results["Draws"] / num_episodes) * 100
    
    avg_t1 = np.mean(agent1_times) * 1000 if agent1_times else 0
    avg_t2 = np.mean(agent2_times) * 1000 if agent2_times else 0
    
    print(f"Results:")
    print(f"  {agent1_name} Wins: {results[agent1_name]} ({a1_win_rate:.1f}%)")
    print(f"  {agent2_name} Wins: {results[agent2_name]} ({a2_win_rate:.1f}%)")
    print(f"  Draws: {results['Draws']} ({draw_rate:.1f}%)")
    print(f"Performance:")
    print(f"  {agent1_name} Average Move Time: {avg_t1:.2f} ms")
    print(f"  {agent2_name} Average Move Time: {avg_t2:.2f} ms")
    
    # Calculate relative speedup if comparing search agents
    if avg_t1 > 0 and avg_t2 > 0 and ("minimax" in agent1_name.lower() or "alpha" in agent1_name.lower()) and ("minimax" in agent2_name.lower() or "alpha" in agent2_name.lower()):
        s1 = avg_t1 if "minimax" in agent1_name.lower() else avg_t2
        s2 = avg_t2 if "alpha" in agent2_name.lower() else avg_t1
        speedup = s1 / s2
        print(f"  >> Alpha-Beta Pruning speedup factor: {speedup:.2f}x faster!")
        
    return results, avg_t1, avg_t2

if __name__ == "__main__":
    print("Initializing ConnectX Tournament evaluation...")
    
    # 1. Random vs Minimax
    run_tournament(minimax_agent, "Minimax (Depth 3)", random_agent, "Random", num_episodes=20)
    
    # 2. Random vs Alpha-Beta
    run_tournament(alphabeta_agent, "Alpha-Beta (Depth 3)", random_agent, "Random", num_episodes=20)
    
    # 3. Minimax vs Alpha-Beta (Head-to-head speed/win check)
    run_tournament(alphabeta_agent, "Alpha-Beta (Depth 3)", minimax_agent, "Minimax (Depth 3)", num_episodes=20)
