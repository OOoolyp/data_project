"""第四题地图上的同 f 排序对照；独立运行，不修改原实验。

python treasure_tie_experiments.py
"""
import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from maze import astar_maze, manhattan, zero_heuristic
from treasure import GRID, POSITIONS, entry_cost


def search(source, target, larger_g=False, heuristic=manhattan):
    stats = {}
    path = astar_maze(POSITIONS[source], POSITIONS[target], GRID,
                      heuristic=heuristic, stats=stats,
                      move_cost=lambda pos: entry_cost(GRID, pos),
                      prefer_larger_g=larger_g)
    assert path and path[0] == POSITIONS[source] and path[-1] == POSITIONS[target]
    assert all(abs(a[0]-b[0])+abs(a[1]-b[1]) == 1 for a, b in zip(path, path[1:]))
    cost = sum(entry_cost(GRID, pos) for pos in path[1:])
    return cost, stats['visited_nodes']


def timed_search(source, target, larger_g):
    # 计时只包含 A* 调用；路径代价求和、正确性检查不计入。
    stats = {}
    started = perf_counter_ns()
    path = astar_maze(POSITIONS[source], POSITIONS[target], GRID,
                      heuristic=manhattan, stats=stats,
                      move_cost=lambda pos: entry_cost(GRID, pos),
                      prefer_larger_g=larger_g)
    elapsed = (perf_counter_ns() - started) / 1000
    return path, stats['visited_nodes'], elapsed


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(repeats=20):
    pairs = [(s, t) for s in POSITIONS for t in POSITIONS if s != t]
    rows = []
    for source, target in pairs:
        expected, _ = search(source, target, heuristic=zero_heuristic)
        small_cost, small_nodes = search(source, target)
        large_cost, large_nodes = search(source, target, True)
        assert small_cost == large_cost == expected
        times = {False: [], True: []}
        for repeat in range(repeats):
            for larger in ((False, True) if repeat % 2 == 0 else (True, False)):
                path, nodes, elapsed = timed_search(source, target, larger)
                assert sum(entry_cost(GRID, pos) for pos in path[1:]) == expected
                assert nodes == (large_nodes if larger else small_nodes)
                times[larger].append(elapsed)
        rows.append(dict(source=source, target=target, optimal_cost=expected,
                         small_g_visited=small_nodes, large_g_visited=large_nodes,
                         saved_nodes=small_nodes-large_nodes,
                         reduction_ratio=(small_nodes-large_nodes)/small_nodes,
                         small_g_median_us=median(times[False]),
                         large_g_median_us=median(times[True]), repeats=repeats))
    # 整批 30 次查询单独计时，不能把逐查询中位数之和当作批次中位数。
    batch_times = {False: [], True: []}
    for repeat in range(repeats):
        for larger in ((False, True) if repeat % 2 == 0 else (True, False)):
            started = perf_counter_ns()
            for source, target in pairs:
                astar_maze(POSITIONS[source], POSITIONS[target], GRID,
                           heuristic=manhattan, stats={},
                           move_cost=lambda pos: entry_cost(GRID, pos),
                           prefer_larger_g=larger)
            batch_times[larger].append((perf_counter_ns()-started)/1000)
    wins = sum(r['saved_nodes'] > 0 for r in rows)
    ties = sum(r['saved_nodes'] == 0 for r in rows)
    losses = len(rows)-wins-ties
    small_total = sum(r['small_g_visited'] for r in rows)
    summary = []
    for larger, name in [(False, 'small_g'), (True, 'large_g')]:
        total = sum(r['large_g_visited' if larger else 'small_g_visited'] for r in rows)
        summary.append(dict(strategy=name, queries=len(rows), total_visited_nodes=total,
                            batch_median_us=median(batch_times[larger]),
                            reduction_vs_small_g=(small_total-total)/small_total,
                            fewer_than_other=sum((r['saved_nodes'] > 0 if larger else r['saved_nodes'] < 0) for r in rows),
                            equal_to_other=ties, repeats=repeats))
    output = Path(__file__).resolve().parent / 'outputs'
    write_csv(output / 'question4_tie_queries.csv', rows)
    write_csv(output / 'question4_tie_summary.csv', summary)
    for row in summary:
        print(row)
    print(f'大 g 访问数胜/平/负：{wins}/{ties}/{losses}；30 个点对代价全部一致。')
    return rows, summary


if __name__ == '__main__':
    run()
