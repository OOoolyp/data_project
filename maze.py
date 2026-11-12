import heapq


def manhattan(position, goal):
    """计算两个坐标之间的曼哈顿距离。"""
    return (
        abs(position[0] - goal[0])
        + abs(position[1] - goal[1])
    )

def zero_heuristic(position, goal):
    """零启发函数。不使用距离估计。"""
    return 0

def astar_maze(start, goal, grid, heuristic=manhattan, stats=None, move_cost=None,
               prefer_larger_g=False):
    """返回从 start 到 goal 的最短路径；无解时返回 []。"""
    if stats is not None:
        stats.clear()
        stats.update(visited_nodes=0)
    if not grid or not grid[0]:
        return []
    if move_cost is None:
        move_cost = lambda position: 1

    rows, cols = len(grid), len(grid[0])

    def is_walkable(position):
        row, col = position
        return (
            0 <= row < rows
            and 0 <= col < cols
            and grid[row][col] != "X"
        )

    if not is_walkable(start) or not is_walkable(goal):
        return []

    # 默认按 (f, g, 坐标) 排序；实验可选 (f, -g, 坐标)。
    open_heap = [(heuristic(start, goal), 0, start)]

    # 已发现的、从起点到各坐标的最低代价。
    g_score = {start: 0}

    # 记录路径中的前驱节点。
    came_from = {}

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]

    while open_heap:
        _, queued_g, current = heapq.heappop(open_heap)
        # 队列中的 -g 只用于排序，实际代价仍使用正的 g。
        current_g = -queued_g if prefer_larger_g else queued_g

        # 同一坐标可能多次入堆，跳过已经过时的记录。
        if current_g > g_score[current]:
            continue

        # 统计有效出队的节点，包括起点和终点；过时队列记录不计。
        if stats is not None:
            stats["visited_nodes"] += 1

        if current == goal:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()
            return path

        
        row, col = current

        for dr, dc in directions:
            neighbor = (row + dr, col + dc)

            if not is_walkable(neighbor):
                continue

            new_g = current_g + move_cost(neighbor)

            if new_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = new_g
                came_from[neighbor] = current

                new_f = new_g + heuristic(neighbor, goal)
                heapq.heappush(
                    open_heap,
                    (new_f, -new_g if prefer_larger_g else new_g, neighbor),
                )

    return []
