import numpy as np

def minimax_agent(obs, config):
    """
    Minimax search agent with heuristic board evaluation.
    """
    # Heuristic weights for game states
    WIN_SCORE = 100000
    THREE_IN_A_ROW_SCORE = 10
    TWO_IN_A_ROW_SCORE = 2
    CENTER_COLUMN_WEIGHT = 3
    OPPONENT_THREE_IN_A_ROW_PENALTY = 800  # High penalty to force blocking

    def get_bottom_empty(board, col):
        """
        Finds the lowest empty row in a given column.
        Connect Four columns fill from bottom (index 5*7+col) to top (col).
        """
        org = col
        while col < len(board):
            if col + config.columns < len(board):
                if board[col + config.columns] != 0:
                    return col
            col += config.columns
        return org if col - config.columns < 0 else col - config.columns

    def is_valid_col(board, col):
        """
        Checks if a column has space at the top.
        """
        return board[col] == 0

    def get_all_valid_cols(board):
        """
        Returns all columns that can receive a checker.
        """
        return [c for c in range(config.columns) if is_valid_col(board, c)]

    def score_window(window, mark):
        """
        Scores a window of 4 consecutive spaces on the grid.
        """
        opponent = 3 - mark
        score = 0
        
        # Self configurations
        if window.count(mark) == 4:
            score += WIN_SCORE
        elif window.count(mark) == 3 and window.count(0) == 1:
            score += THREE_IN_A_ROW_SCORE
        elif window.count(mark) == 2 and window.count(0) == 2:
            score += TWO_IN_A_ROW_SCORE
            
        # Opponent configurations (blocking behavior)
        if window.count(opponent) == 3 and window.count(0) == 1:
            score -= OPPONENT_THREE_IN_A_ROW_PENALTY
            
        return score

    def score_board(board, mark):
        """
        Evaluates the entire board state from the perspective of 'mark'.
        """
        score = 0
        rows = config.rows
        cols = config.columns
        grid = [board[r*cols:(r+1)*cols] for r in range(rows)]
        
        # 1. Horizontal evaluation
        for r in range(rows):
            for c in range(cols - 3):
                window = grid[r][c:c+4]
                score += score_window(window, mark)
        
        # 2. Vertical evaluation
        for c in range(cols):
            for r in range(rows - 3):
                window = [grid[r+i][c] for i in range(4)]
                score += score_window(window, mark)
        
        # 3. Positively sloped diagonals
        for r in range(rows - 3):
            for c in range(cols - 3):
                window = [grid[r+i][c+i] for i in range(4)]
                score += score_window(window, mark)
        
        # 4. Negatively sloped diagonals
        for r in range(3, rows):
            for c in range(cols - 3):
                window = [grid[r-i][c+i] for i in range(4)]
                score += score_window(window, mark)
        
        # 5. Center Column control (often key in Connect 4)
        center_col = cols // 2
        center = [grid[r][center_col] for r in range(rows)]
        score += center.count(mark) * CENTER_COLUMN_WEIGHT
        
        return score

    def minimax(board, depth, is_maximizing, mark):
        """
        Standard recursive Minimax search.
        """
        valid_cols = get_all_valid_cols(board)
        
        # Base case: depth limit reached or terminal state (rough check)
        if depth == 0 or len(valid_cols) == 0:
            return score_board(board, mark)
            
        if is_maximizing:
            maxi = -float('inf')
            for col in valid_cols:
                row = get_bottom_empty(board, col)
                board[row] = mark
                score = minimax(board, depth - 1, False, mark)
                board[row] = 0  # Backtrack
                maxi = max(maxi, score)
            return maxi
        else:
            mini = float('inf')
            for col in valid_cols:
                row = get_bottom_empty(board, col)
                board[row] = 3 - mark
                score = minimax(board, depth - 1, True, mark)
                board[row] = 0  # Backtrack
                mini = min(mini, score)
            return mini

    def best_move(board, mark):
        """
        Main decision loop for minimax.
        """
        valid_cols = get_all_valid_cols(board)
        if not valid_cols:
            return 0
            
        best_col = valid_cols[0]
        best_score = -float('inf')
        
        # Simple depth limit of 3 to avoid timeouts
        depth = 3
        
        for col in valid_cols:
            row = get_bottom_empty(board, col)
            board[row] = mark
            score = minimax(board, depth, False, mark)
            board[row] = 0  # Backtrack
            
            if score > best_score:
                best_score = score
                best_col = col
                
        return int(best_col)

    # Note: Copying the board is crucial so we don't modify the environment state in place
    board_copy = list(obs.board)
    return best_move(board_copy, obs.mark)
