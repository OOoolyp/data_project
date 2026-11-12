from treasure import run_question_four
from maze import astar_maze, manhattan, zero_heuristic
from weighted import astar_weighted, weighted_manhattan
from minmax import TreeNode, minimax, alpha_beta


def run_question_one():
    """题目一：比较两种启发函数的迷宫搜索结果。"""
    grid = [
        ["S", ".", ".", "X", "."],
        [".", "X", ".", ".", "."],
        [".", "X", ".", "X", "."],
        [".", ".", ".", "X", "E"],
        ["X", "X", ".", ".", "."],
    ]
    start = (0, 0)
    goal = (3, 4)

    print("=" * 50)
    print("题目一：迷宫寻路")
    print("=" * 50)

    heuristics = [
        ("h=0", zero_heuristic),
        ("曼哈顿距离", manhattan),
    ]

    for name, heuristic in heuristics:
        stats = {}
        path = astar_maze(
            start,
            goal,
            grid,
            heuristic=heuristic,
            stats=stats,
        )

        print(f"\n启发函数：{name}")
        print("最短路径：", path)

        if path:
            print("移动步数：", len(path) - 1)
        else:
            print("不存在可行路径")

        print("访问节点数：", stats["visited_nodes"])

        assert path, "题目一样例应存在路径"
        assert path[0] == start and path[-1] == goal
        assert len(path) - 1 == 7, "题目一样例应为 7 步"


def run_question_two():
    """题目二：计算加权地形中的最小移动代价。"""
    grid = [
        ["S", 1, 1, 8, 1],
        [1, 8, 3, 1, 1],
        [1, 8, 1, 8, 1],
        [1, 1, 1, 8, 1],
        [8, 8, 1, 1, "E"],
    ]
    start = (0, 0)
    goal = (4, 4)

    print("\n" + "=" * 50)
    print("题目二：加权地形")
    print("=" * 50)

    heuristics = [
        ("h=0", zero_heuristic),
        ("修正后的曼哈顿距离", weighted_manhattan),
    ]
    results = {}

    for name, heuristic in heuristics:
        stats = {}
        cost = astar_weighted(
            start,
            goal,
            grid,
            stats=stats,
            heuristic=heuristic,
        )
        results[name] = cost

        print(f"\n启发函数：{name}")
        if cost == -1:
            print("不存在可行路径")
        else:
            print("最小总代价：", cost)
        print("访问节点数：", stats["visited_nodes"])

        assert cost == 7, "题目二样例的最小总代价应为 7"

    assert results["h=0"] == results["修正后的曼哈顿距离"], (
        "两种启发函数的最小总代价应一致"
    )


def build_question_three_tree():
    """构建题目三原始示例，保留共享的 max2 节点。"""
    # 叶子节点
    leaf1 = TreeNode(value=3)
    leaf2 = TreeNode(value=5)
    leaf3 = TreeNode(value=6)
    leaf4 = TreeNode(value=9)
    leaf5 = TreeNode(value=1)
    leaf6 = TreeNode(value=2)

    # 中间层 MAX；max2 按 PDF 示例由两个 MIN 节点共享。
    max1 = TreeNode(children=[leaf1, leaf2])
    max2 = TreeNode(children=[leaf3, leaf4])
    max3 = TreeNode(children=[leaf5, leaf6])
    min1 = TreeNode(children=[max1, max2])
    min2 = TreeNode(children=[max2, max3])
    return TreeNode(children=[min1, min2])


def run_question_three():
    """验证题目三示例，默认从左到右访问。"""
    root = build_question_three_tree()

    print("\n" + "=" * 50)
    print("题目三：极大极小博弈树的最佳得分")
    print("=" * 50)

    results = {}
    for name, algorithm in [("Minimax", minimax), ("Alpha-beta", alpha_beta)]:
        stats = {}
        score = algorithm(root, stats=stats)
        results[name] = score
        print(f"\n算法：{name}")
        print("最佳得分：", score)
        print("访问节点次数：", stats["visited_nodes"])
        print("叶子评估次数：", stats["evaluated_leaves"])
        print("有效剪枝次数：", stats["cutoffs"])
        assert score == 5, "题目三样例的最佳得分应为 5"

    assert results["Minimax"] == results["Alpha-beta"]


def main():
    run_question_one()
    run_question_two()
    run_question_three()
    run_question_four()
    print("\n题目一、题目二、题目三、题目四的样例验证通过。")


if __name__ == "__main__":
    main()
