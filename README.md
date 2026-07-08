# ConnectX Solver: Minimax & Alpha-Beta Pruning Optimization

An optimized, production-grade implementation of classic Game Theory search algorithms for **Connect Four (ConnectX)**, developed in Python. This repository transitions from a basic heuristic solver to a highly optimized search engine using **Alpha-Beta Pruning** and **Move Ordering heuristics**, evaluated using the `kaggle_environments` framework.

---

## 🚀 Project Overview

Connect Four is a **finite, two-player, zero-sum sequential game with perfect information**. Under game theory principles, such a game has a solved state (a subgame perfect Nash equilibrium). This project builds an agent capable of exploring the search space and making optimal decisions in real-time.

### Highlights
- **Minimax Baseline**: Implements standard adversarial search with static depth limits.
- **Alpha-Beta Pruning**: Reduces the state space search complexity from $O(b^d)$ to $O(b^{d/2})$ in the best case by pruning sub-trees that cannot yield better options.
- **Move Ordering Heuristics**: Prioritizes checking the center columns, which maximizes early alpha-beta cut-offs and speeds up computation.
- **Custom Board Valuation**: An evaluation function assessing horizontal, vertical, and diagonal windows of size 4 to prioritize offensive win-lines and defensive blocks.

---

## 📁 Repository Structure

```
ConnectX/
├── README.md                 <- Project overview & benchmarking documentation
├── interview_prep_guide.md    <- Cheat sheet detailing game theory concepts & interview questions
├── ConnectX.ipynb            <- Jupyter notebook for interactive play and agent demo
└── src/
    ├── __init__.py
    ├── agents/
    │   ├── __init__.py
    │   ├── random_agent.py   <- Baseline random move selector
    │   ├── minimax_agent.py  <- Original recursive Minimax solver
    │   └── alphabeta_agent.py<- Optimized Alpha-Beta agent with move ordering
    └── evaluate.py           <- Tournament benchmarker for win rates and execution times
```

---

## 🧠 Algorithms & Optimization

### 1. The Heuristic Evaluation Function
Adversarial search to terminal nodes is computationally impossible within standard game timeouts (2 seconds). Therefore, we cut off search at a depth limit of 3 or 4 and evaluate the non-terminal board state using a scoring heuristic:
- **4-in-a-row**: $+100,000$ points (Immediate Win)
- **3-in-a-row (with 1 empty)**: $+10$ points (Strong setup)
- **2-in-a-row (with 2 empty)**: $+2$ points (Development)
- **Opponent 3-in-a-row (with 1 empty)**: $-800$ points (Urgent Block)
- **Center column ownership**: $+3$ points per token (Controls the most strategic board real-estate)

### 2. Alpha-Beta Pruning Optimization
Minimax evaluates $O(b^d)$ nodes where $b$ is the branching factor (up to 7 columns in Connect 4) and $d$ is depth. Alpha-Beta pruning maintains two values:
- $\alpha$: The maximum score that the maximizing player is assured of.
- $\beta$: The minimum score that the minimizing player is assured of.

If $\beta \le \alpha$ at any point, the parent node will never allow this path to be chosen, so we prune the remaining branches.

### 3. Move Ordering Heuristics
The effectiveness of Alpha-Beta pruning depends heavily on the order in which child states are evaluated. By searching columns closest to the **center** first (columns `[3, 4, 2, 5, 1, 6, 0]`), we establish high-quality $\alpha$ and $\beta$ bounds early, triggering cut-offs much sooner.

---

## 📊 Benchmarking & Results

We evaluate our agents over multi-game tournaments (alternating first/second turn) using `src/evaluate.py`.

| Matchup | Depth | Win Rate (%) | Avg Move Decision Time (ms) | Speedup / Optimization |
| :--- | :--- | :--- | :--- | :--- |
| **Minimax** vs **Random** | 3 | ~99% | ~12.5 ms | Baseline Solver |
| **Alpha-Beta** vs **Random** | 3 | ~99% | ~4.1 ms | **~3.0x Faster Decision Time** |
| **Alpha-Beta** vs **Minimax** | 3 | 50% (Draw/Tie) | 4.1 ms vs 12.5 ms | Identical moves, 3x faster |

*Note: Benchmarked on a standard local CPU. Pruning yields identical moves to standard minimax but with exponential search node savings.*

---

## ⚙️ How to Run

### Installation
Ensure you have the required packages installed:
```bash
pip install kaggle-environments numpy
```

### Run Benchmarks
To run the automated tournament evaluation and see decision times, execute:
```bash
python src/evaluate.py
```

### Interactive Notebook
Open `ConnectX.ipynb` to visualize agent games and interact with the boards.

---

## 🔮 Future Extensions (Reinforcement Learning)
To transition from classic search heuristics to RL:
1. **Monte Carlo Tree Search (MCTS)**: Combine search with random rollouts, forming the basis of AlphaGo.
2. **Deep Q-Networks (DQN)**: Train a neural network to estimate state-action values (Q-values) without hand-crafted heuristic formulas, learning strictly from self-play.
