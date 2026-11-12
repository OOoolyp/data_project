# 实验二：搜索算法

实现 A*、Minimax 与 Alpha–Beta，包含迷宫、加权地形、博弈树和竞争选宝四题，以及排序、地标启发和贪心对照实验。

## 环境与实验设置

- 建议 Python 3.10+；搜索与实验使用标准库，绘图另需 `matplotlib`。
- 网格仅允许上下左右移动。题目一每步代价为 1；题目二进入 E 免费；题目四进入 A、B、宝藏格代价均为 1。
- 第四题双方轮流选宝，先用 A* 建立距离表，再用 Minimax / Alpha–Beta 查表决策，比较 H=2、H=4。
- 主要统计有效访问节点数；耗时先预运行，再轮换策略顺序重复 20 次，取中位数。
- 地标取 T2、T3，全图实验固定同 f 优先大 g，排除障碍和地标作为端点，共 1190 个有向查询；另计预处理开销。

## 运行

在本目录打开终端，先运行四题样例，生成后续实验需要的距离矩阵：

```bash
python main.py
```

拓展实验可分别运行：

| 命令 | 内容 |
|---|---|
| `python Astar_experiments.py` | 五类固定场景及空地图专项实验 |
| `python treasure_tie_experiments.py` | 第四题地图上同 f 时大 g / 小 g 对比 |
| `python all_pairs_landmark_experiments.py` | 全图非地标端点的组合地标启发对照 |
| `python minmax_experiments.py` | 题目三不同访问顺序与剪枝效果 |
| `python greedy_order_experiments.py` | 第四题即时收益排序及完全贪心对照 |

生成报告插图：

```bash
python -m pip install matplotlib
python plot_report_figures.py
```

绘图使用微软雅黑或黑体，缺少中文字体时需自行安装。CSV 自动写入 `outputs/`，PNG、SVG 写入 `outputs/figures/`；再次运行会覆盖对应结果。耗时随运行环境变化，最优代价与节点计数可用于复核正确性。报告见 `0report.md`。
