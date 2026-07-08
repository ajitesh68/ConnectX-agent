import numpy as np

def random_agent(obs, config):
    """
    Selects a random valid column.
    """
    valid_cols = [c for c in range(config.columns) if obs.board[c] == 0]
    if not valid_cols:
        return 0
    return int(np.random.choice(valid_cols))
