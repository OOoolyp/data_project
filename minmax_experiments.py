"""题目三访问顺序实验：python minmax_experiments.py。

节点数按递归访问次数统计，共享子树按展开后的路径重复计数。
cutoffs 只统计实际跳过后续分支的截断次数。
"""
import csv
from pathlib import Path
from statistics import mean

from main import build_question_three_tree
from minmax import minimax, alpha_beta, original_order, reversed_order, sample_order


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    root = build_question_three_tree()
    # 排序不能改变原树，尤其不能原地修改共享节点的 children。
    def snapshot(node):
        return (id(node), node.value, tuple(snapshot(c) for c in node.children))
    before = snapshot(root)
    baseline = {}
    expected = minimax(root, stats=baseline)
    assert expected == 5
    rows = []
    cases = ("original", "reversed", "middle", "best")
    for order_name in cases:
        for name, algorithm in [("minimax", minimax), ("alpha_beta", alpha_beta)]:
            order = {"original": original_order, "reversed": reversed_order}.get(order_name)
            if order_name in ("middle", "best"):
                order = sample_order(root, order_name)
            stats = {}
            score = algorithm(root, stats=stats, order=order)
            assert score == expected, (order_name, name, score)
            if name == "alpha_beta" and order_name in ("middle", "best"):
                assert stats["visited_nodes"] == (15 if order_name == "middle" else 11)
            assert snapshot(root) == before, "排序修改了原树"
            total = baseline["visited_nodes"]
            skipped = total - stats["visited_nodes"]
            rows.append(dict(order=order_name, algorithm=name, score=score,
                             **stats, full_tree_nodes=total, skipped_nodes=skipped,
                             skipped_ratio=skipped / total,
                             saved_leaf_evaluations=baseline["evaluated_leaves"] - stats["evaluated_leaves"]))
    summary = []
    for order_name in ("original", "reversed", "middle", "best"):
        for algorithm in ("minimax", "alpha_beta"):
            group = [r for r in rows if r["order"] == order_name and r["algorithm"] == algorithm]
            summary.append(dict(order=order_name, algorithm=algorithm, runs=len(group), score=expected,
                visited_nodes_mean=mean(r["visited_nodes"] for r in group),
                visited_nodes_min=min(r["visited_nodes"] for r in group),
                visited_nodes_max=max(r["visited_nodes"] for r in group),
                evaluated_leaves_mean=mean(r["evaluated_leaves"] for r in group),
                cutoffs_mean=mean(r["cutoffs"] for r in group),
                skipped_nodes_mean=mean(r["skipped_nodes"] for r in group),
                skipped_ratio_mean=mean(r["skipped_ratio"] for r in group)))
    output = Path(__file__).resolve().parent / "outputs"
    save_csv(output / "question3_order_summary.csv", summary)
    for r in summary:
        print(f'{r["order"]:8} {r["algorithm"]:10} runs={r["runs"]:2} '
              f'score={r["score"]} visits={r["visited_nodes_mean"]:.2f} '
              f'range=[{r["visited_nodes_min"]}, {r["visited_nodes_max"]}] '
              f'leaves={r["evaluated_leaves_mean"]:.2f} '
              f'cutoffs={r["cutoffs_mean"]:.2f} skipped={r["skipped_ratio_mean"]:.2%}')
    print(f"验证通过，CSV 已保存到 {output}")


if __name__ == "__main__":
    run()
