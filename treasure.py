"""题目四基础版：A* 预计算距离，Minimax / Alpha-beta 查表决策。

运行 python treasure.py，或通过 main.py 运行全部题目。
"""
import csv
from dataclasses import dataclass
from pathlib import Path

from maze import astar_maze, manhattan


GRID = [
    ['A', 1, 1, 'X', 2, 1, 'T1'],
    [1, 'X', 6, 'X', 1, 'X', 1],
    [1, 1, 'T2', 1, 1, 1, 1],
    ['X', 1, 'X', 8, 'X', 1, 'X'],
    [1, 1, 1, 1, 'T3', 1, 1],
    [1, 'X', 9, 'X', 1, 'X', 1],
    ['T4', 1, 1, 'X', 1, 1, 'B'],
]
POSITIONS = {'A': (0, 0), 'B': (6, 6), 'T1': (0, 6),
             'T2': (2, 2), 'T3': (4, 4), 'T4': (6, 0)}
VALUES = {'T1': 9, 'T2': 6, 'T3': 7, 'T4': 7}


def entry_cost(grid, position):
    cell = grid[position[0]][position[1]]
    return cell if isinstance(cell, (int, float)) else 1


def build_distance_table(grid, positions, stats=None):
    """按有向点对分别计算：进入格子的代价一般不能假设对称。"""
    if stats is not None:
        stats.clear()
        stats.update(astar_calls=0, visited_nodes=0)
    table = {}
    for source, start in positions.items():
        table[source] = {}
        for target, goal in positions.items():
            if source == target:
                table[source][target] = 0
                continue
            search_stats = {}
            path = astar_maze(start, goal, grid, heuristic=manhattan,
                              move_cost=lambda p: entry_cost(grid, p),
                              stats=search_stats)
            table[source][target] = (sum(entry_cost(grid, p) for p in path[1:])
                                     if path else float('inf'))
            if stats is not None:
                stats['astar_calls'] += 1
                stats['visited_nodes'] += search_stats['visited_nodes']
    return table


@dataclass(frozen=True)
class GameState:
    position_a: str = 'A'
    position_b: str = 'B'
    remaining: tuple = ('T1', 'T2', 'T3', 'T4')
    score_a: int = 0
    score_b: int = 0
    player: str = 'A'

    @property
    def utility(self):
        return self.score_a - self.score_b


def take_treasure(state, target, distances, values):
    if target not in state.remaining:
        raise ValueError('只能选择尚未获得的宝藏')
    position = state.position_a if state.player == 'A' else state.position_b
    cost = distances[position][target]
    if cost == float('inf'):
        raise ValueError('所选宝藏不可达')
    gain = values[target] - cost
    remaining = tuple(t for t in state.remaining if t != target)
    if state.player == 'A':
        return GameState(target, state.position_b, remaining,
                         state.score_a + gain, state.score_b, 'B')
    return GameState(state.position_a, target, remaining,
                     state.score_a, state.score_b + gain, 'A')


def order_treasures(state, distances, values, mode="original"):
    """双方均按自身即时收益排序；排序只指导访问，不能直接剪枝。"""
    if mode == "original":
        return list(state.remaining)
    if mode not in ("gain_desc", "gain_asc"):
        raise ValueError("未知的行动排序模式")
    position = state.position_a if state.player == "A" else state.position_b
    sign = -1 if mode == "gain_desc" else 1
    return sorted(state.remaining,
                  key=lambda target: (sign*(values[target]-distances[position][target]), target))


def solve_treasure(distances, values, depth, *, pruning=False, state=None, stats=None, order="original"):
    """depth 按单方的一次选宝行动计数。默认原始顺序，可按即时收益排序；不缓存。"""
    if depth < 0:
        raise ValueError('搜索深度不能小于 0')
    if state is None:
        state = GameState(remaining=tuple(values))
    if stats is None:
        stats = {}
    stats.clear()
    stats.update(visited_nodes=0, evaluated_leaves=0, cutoffs=0)

    def search(current, remaining_depth, alpha, beta):
        stats['visited_nodes'] += 1
        if remaining_depth == 0 or not current.remaining:
            stats['evaluated_leaves'] += 1
            return current.utility, None
        maximizing = current.player == 'A'
        best = float('-inf') if maximizing else float('inf')
        best_target = None
        for index, target in enumerate(order_treasures(current, distances, values, order)):
            child = take_treasure(current, target, distances, values)
            value, _ = search(child, remaining_depth - 1, alpha, beta)
            if best_target is None or (value > best if maximizing else value < best):
                best, best_target = value, target
            if pruning:
                if maximizing:
                    alpha = max(alpha, best)
                else:
                    beta = min(beta, best)
                if alpha >= beta:
                    if index < len(current.remaining) - 1:
                        stats['cutoffs'] += 1
                    break
        return best, best_target

    value, target = search(state, depth, float('-inf'), float('inf'))
    return {'best_target': target, 'best_value': value}


def run_question_four():
    distances_stats = {}
    distances = build_distance_table(GRID, POSITIONS, distances_stats)
    labels = list(POSITIONS)
    print('\n题目四：先 A* 建表，再 Minimax / Alpha-beta 查表')
    print('起点\\终点,' + ','.join(labels))
    for source in labels:
        print(source + ',' + ','.join(str(distances[source][t]) for t in labels))
    print('A* 预计算统计：', distances_stats)
    rows = []
    for depth, expected in [(2, {'best_target': 'T2', 'best_value': -1}),
                            (4, {'best_target': 'T3', 'best_value': 3})]:
        baseline = None
        for name, pruning in [('minimax', False), ('alpha_beta', True)]:
            stats = {}
            result = solve_treasure(distances, VALUES, depth, pruning=pruning, stats=stats)
            assert result == expected, (name, depth, result)
            if baseline is None:
                baseline = stats['visited_nodes']
            row = dict(depth=depth, algorithm=name, **result, **stats,
                       skipped_nodes=baseline - stats['visited_nodes'],
                       skipped_ratio=(baseline - stats['visited_nodes']) / baseline)
            rows.append(row)
            print(row)
    output = Path(__file__).resolve().parent / 'outputs'
    output.mkdir(exist_ok=True)
    with (output / 'question4_distances.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source'] + labels)
        writer.writerows([s] + [distances[s][t] for t in labels] for s in labels)
    with (output / 'question4_summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('题目四样例验证通过，CSV 已保存到 outputs/。')


if __name__ == '__main__':
    run_question_four()
