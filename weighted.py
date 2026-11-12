from maze import astar_maze, manhattan


def terrain_cost(cell):
    """第二题：进入不同格子的代价。"""
    if cell in ("S", "E"):
        return 0

    if cell == ".":
        return 1

    return int(cell)

def weighted_manhattan(position, goal):
    """扣除最后进入 E 的免费一步，估计至少需要付费的步数。"""
    return max(manhattan(position, goal) - 1, 0)

def astar_weighted(start, goal, grid, stats=None, heuristic=weighted_manhattan):
    """返回最小总代价；无解返回 -1。"""
    if stats is not None:
        stats.clear()
        stats.update(visited_nodes=0)

    if not grid or not grid[0]:
        return -1

    # 数字地形允许为 0，但不能为负数。
    costs = [
        terrain_cost(cell)
        for row in grid
        for cell in row
        if cell not in ("X", "S", "E")
    ]

    if any(cost < 0 for cost in costs):
        raise ValueError("A* 的地形代价不能为负数")

    min_cost = min(costs, default=0)

    def move_cost(position):
        row, col = position
        return terrain_cost(grid[row][col])

    def terrain_heuristic(position, target):
        return heuristic(position, target) * min_cost

    path = astar_maze(
        start,
        goal,
        grid,
        heuristic=terrain_heuristic,
        stats=stats,
        move_cost=move_cost,
    )

    if not path:
        return -1

    # 起点不收费，只计算后续进入的格子。
    return sum(move_cost(position) for position in path[1:])
