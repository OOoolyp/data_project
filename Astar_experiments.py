"""固定场景增补实验。运行：python Astar_experiments.py。"""

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from maze import astar_maze, manhattan, zero_heuristic
from treasure import entry_cost


@dataclass
class Case:
    name: str
    question: int
    grid: list
    start: tuple
    goal: tuple
    expected_cost: int


def make_case(name, question, grid, start, goal, expected_cost):
    """复制地图并标记端点，避免多个案例共享可变地图。"""
    grid = [row[:] for row in grid]
    grid[start[0]][start[1]] = "S"
    grid[goal[0]][goal[1]] = "E"
    return Case(name, question, grid, start, goal, expected_cost)


def build_cases():
    """五类固定场景统一使用题目四规则；空旷类含两种布局。"""
    cases = []
    # 一、空旷：保留对角和水平布局，观察同 f 平台的影响。
    for label, start, goal, cost in [
        ("空旷-对角", (0, 0), (20, 20), 40),
        ("空旷-水平", (10, 0), (10, 20), 20),
    ]:
        cases.append(make_case(label, 4, [[1] * 21 for _ in range(21)], start, goal, cost))
    # 二、单通道：全部进入代价为 1，缺少可避免的分支。
    cases.append(make_case("单通道", 4, [[1] * 41], (0, 0), (0, 40), 40))
    # 三、长墙绕行；四、封闭缺口形成无解。
    grid = [[1] * 21 for _ in range(21)]
    for row in range(20):
        grid[row][10] = "X"
    cases.append(make_case("长墙绕行", 4, grid, (2, 2), (2, 18), 52))
    grid[20][10] = "X"
    cases.append(make_case("无解", 4, grid, (2, 2), (2, 18), -1))
    # 五、高代价捷径：直走 4 步代价 9+9+9+1=28；绕行 6 步代价 6。
    cases.append(make_case("高代价捷径", 4, [[1, 9, 9, 9, 1], [1] * 5],
                           (0, 0), (0, 4), 6))
    return cases


def solve(case, heuristic, prefer_larger_g=False):
    """按题目四规则计费：起点不收费，进入终点代价为 1。"""
    stats = {}
    path = astar_maze(case.start, case.goal, case.grid, heuristic=heuristic,
                      stats=stats, move_cost=lambda pos: entry_cost(case.grid, pos),
                      prefer_larger_g=prefer_larger_g)
    cost = sum(entry_cost(case.grid, pos) for pos in path[1:]) if path else -1
    return cost, stats


def compare_case(case, repeats=20, compare_ties=False):
    """先验证并预热，再交替计时；计时不含地图生成、打印和检查。"""
    informed = manhattan
    strategies = [("零启发", zero_heuristic, False), ("曼哈顿", informed, False)]
    if compare_ties:
        assert case.question == 1
        strategies.append(("曼哈顿-优先较大g", manhattan, True))
    results = {}
    for name, heuristic, larger_g in strategies:
        cost, stats = solve(case, heuristic, larger_g)
        assert cost == case.expected_cost, (
            f"{case.name}/题目{case.question}/{name}: "
            f"预期 {case.expected_cost}，实际 {cost}"
        )
        results[name] = {"cost": cost, **stats, "times": []}

    for iteration in range(repeats):
        # 循环轮换首个运行的策略，避免总让同一种方法先运行。
        offset = iteration % len(strategies)
        order = strategies[offset:] + strategies[:offset]
        for name, heuristic, larger_g in order:
            started = perf_counter_ns()
            solve(case, heuristic, larger_g)
            elapsed = perf_counter_ns() - started
            results[name]["times"].append(elapsed / 1000)

    print(f"\n题目{case.question} / {case.name}")
    print("启发函数    最优代价    访问节点    中位耗时(微秒)")
    for name, _, _ in strategies:
        result = results[name]
        result["median_us"] = median(result.pop("times"))
        print(
            f"{name:<8} {result['cost']:>6} {result['visited_nodes']:>11} "
            f"{result['median_us']:>16.2f}"
        )

    zero_nodes = results["零启发"]["visited_nodes"]
    informed_nodes = results["曼哈顿"]["visited_nodes"]
    if zero_nodes:
        print(f"访问节点减少比例：{(zero_nodes - informed_nodes) / zero_nodes:.1%}")
    if case.name in ("单通道", "无解"):
        assert zero_nodes == informed_nodes, "单通道或无解场景的访问数应一致"
    return results


def main():
    print("固定场景实验：每种方法预运行一次，交替计时 20 次，取中位数。")
    print("固定场景采用题目四计费规则：进入数字格按权值，起终点格为 1；-1 表示无解。")
    print("使用普通曼哈顿距离，不扣除终点一步；所有地形代价至少为 1。")
    records = {}
    cases = build_cases()
    repeats = 20
    for case in cases:
        records[(case.question, case.name)] = compare_case(case, repeats=repeats)

    for case, compare_ties in build_manhattan_cases():
        cases.append(case)
        results = compare_case(case, repeats=repeats, compare_ties=compare_ties)
        records[(case.question, case.name)] = results
        if compare_ties:
            assert results["曼哈顿-优先较大g"]["visited_nodes"] == case.expected_cost + 1
        else:
            assert results["曼哈顿"]["visited_nodes"] == 101
    print("\n全部固定场景及曼哈顿专项实验验证通过。")
    output_path = Path(__file__).resolve().parent / "outputs" / "experiment_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(cases, records, repeats, output_path)
    print(f"结果已保存：{output_path}")


def save_results(cases, records, repeats, output_path):
    """每个场景的每种启发函数占一行；UTF-8 BOM 方便 Excel 识别中文。"""
    columns = [
        "题号", "场景", "地图行数", "地图列数", "起点", "终点",
        "启发函数", "是否有解", "最优代价", "预期代价", "访问节点数",
        "中位耗时_微秒", "计时重复次数",
        "相对零启发访问节点减少比例",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            results = records[(case.question, case.name)]
            baseline = results["零启发"]["visited_nodes"]
            for name, result in results.items():
                label = name
                writer.writerow({
                    "题号": case.question,
                    "场景": case.name,
                    "地图行数": len(case.grid),
                    "地图列数": len(case.grid[0]),
                    "起点": str(case.start),
                    "终点": str(case.goal),
                    "启发函数": label,
                    "是否有解": "是" if result["cost"] != -1 else "否",
                    "最优代价": result["cost"],
                    "预期代价": case.expected_cost,
                    "访问节点数": result["visited_nodes"],
                    "中位耗时_微秒": round(result["median_us"], 3),
                    "计时重复次数": repeats,
                    # 保存为小数，例如 0.5 表示减少 50%；基准为零时留空。
                    "相对零启发访问节点减少比例": (
                        (baseline - result["visited_nodes"]) / baseline
                        if baseline else ""
                    ),
                })


# 以下为题目一的曼哈顿启发专项实验，方案一与方案三。
def build_manhattan_cases():
    cases = []
    # 方案一：宽度和水平目标距离不变，只增加两侧空间。
    # 预期：曼哈顿访问数固定为 101（包含起终点）；零启发随高度增加而访问更多，
    #       最终因目标距离限定搜索范围而趋于稳定。
    for height in (1, 11, 51, 101, 201):
        start, goal = (height // 2, 0), (height // 2, 100)
        grid = [["."] * 101 for _ in range(height)]
        case = make_case(f"方案一-高度{height}", 1, grid, start, goal, 100)
        cases.append((case, False))

    # 方案三：固定 101×101 空地图，起点 (0,0)，逐渐将终点移向对角。
    # 每张地图比较零启发、曼哈顿优先小 g、曼哈顿优先大 g 三种策略。
    # 目的：区分启发信息与 f 相同时排序规则各自的影响。
    # 预期：优先大 g 可沿一条最短路线到达目标，访问数等于最短步数加 1。
    # 此结论仅针对这些空地图，不推广为所有地图都更快。
    for goal_row in (0, 25, 50, 75, 100):
        grid = [["."] * 101 for _ in range(101)]
        case = make_case(
            f"方案三-终点行{goal_row}", 1, grid,
            (0, 0), (goal_row, 100), goal_row + 100,
        )
        cases.append((case, True))
    return cases


if __name__ == "__main__":
    main()
