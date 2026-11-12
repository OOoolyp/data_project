"""T2/T3 公共地标函数；全图实验入口：python all_pairs_landmark_experiments.py。"""
import heapq

from maze import manhattan
from treasure import GRID, POSITIONS, entry_cost

LANDMARKS = {name: POSITIONS[name] for name in ('T2', 'T3')}


def neighbors(node):
    r, c = node
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nxt = r+dr, c+dc
        if 0 <= nxt[0] < len(GRID) and 0 <= nxt[1] < len(GRID[0]) and GRID[nxt[0]][nxt[1]] != 'X':
            yield nxt


def distances_from(source, reverse=False, stats=None):
    """反向搜索沿原边 u->v 返回时，仍收取原边进入 v 的代价。"""
    if stats is not None:
        stats.clear()
        stats["visited_nodes"] = 0
    distances, heap = {source: 0}, [(0, source)]
    while heap:
        cost, node = heapq.heappop(heap)
        if cost != distances[node]:
            continue
        if stats is not None:
            stats["visited_nodes"] += 1
        for nxt in neighbors(node):
            candidate = cost + entry_cost(GRID, node if reverse else nxt)
            if candidate < distances.get(nxt, float('inf')):
                distances[nxt] = candidate
                heapq.heappush(heap, (candidate, nxt))
    return distances


def build_landmarks(stats=None):
    """预处理实际访问数按四次单源搜索累加；不是将调用次数当节点数。"""
    if stats is not None:
        stats.clear()
        stats.update(search_calls=0, visited_nodes=0)
    forward, backward = {}, {}
    for reverse, table in ((False, forward), (True, backward)):
        for name, pos in LANDMARKS.items():
            local = {} if stats is not None else None
            table[name] = distances_from(pos, reverse, stats=local)
            if stats is not None:
                stats['search_calls'] += 1
                stats['visited_nodes'] += local['visited_nodes']
    return forward, backward


def make_heuristic(tables, mode):
    if mode == 'manhattan':
        return manhattan
    if mode not in ('landmark', 'combined'):
        raise ValueError('未知启发模式')
    forward, backward = tables

    def heuristic(node, goal):
        estimates = [manhattan(node, goal) if mode == 'combined' else 0]
        for name in LANDMARKS:
            if node in forward[name] and goal in forward[name]:
                estimates.append(forward[name][goal]-forward[name][node])
            if node in backward[name] and goal in backward[name]:
                estimates.append(backward[name][node]-backward[name][goal])
        return max(estimates)

    return heuristic
