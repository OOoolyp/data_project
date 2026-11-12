"""题目三：Minimax 与 Alpha-beta，支持可插拔的子节点访问顺序。"""



def original_order(children, maximizing):
    """默认从左到右；始终复制列表，避免修改共享节点。"""
    return list(children)


def reversed_order(children, maximizing):
    return list(reversed(children))


def sample_order(root, mode="best"):
    """题目三专用静态顺序；不计算子树价值，不修改 children。

    middle：两个 MIN 都先访问共享的中间 MAX(6,9)。
    best：左 MIN 保持原序，右 MIN 先访问 MAX(1,2)。
    根和叶子层均保持从左到右。仅用于当前固定示例的对照。
    """
    if mode not in ("middle", "best"):
        raise ValueError("mode 必须为 middle 或 best")
    left, right = root.children
    reversed_lists = {id(left.children)} if mode == "middle" else {id(right.children)}

    def order(children, maximizing):
        return list(reversed(children)) if id(children) in reversed_lists else list(children)

    return order


class TreeNode:
    def __init__(self, value=None, children=None):
        self.value = value  # 叶子节点的得分
        self.children = children if children is not None else []  # 子节点列表


def _prepare_stats(stats):
    if stats is not None:
        stats.clear()
        stats.update(visited_nodes=0, evaluated_leaves=0, cutoffs=0)


def _visit(node, stats):
    """统计递归访问次数；共享节点按每次访问计算，不进行缓存。"""
    if stats is not None:
        stats["visited_nodes"] += 1
        if not node.children:
            stats["evaluated_leaves"] += 1
    if not node.children and node.value is None:
        raise ValueError("叶子节点必须提供 value")


def minimax(root, stats=None, order=original_order):
    """根为 MAX，之后逐层交替；返回 MAX 的最佳得分。"""
    _prepare_stats(stats)

    def search(node, maximizing):
        _visit(node, stats)
        if not node.children:
            return node.value

        best = float("-inf") if maximizing else float("inf")
        for child in order(node.children, maximizing):
            value = search(child, not maximizing)
            best = max(best, value) if maximizing else min(best, value)
        return best

    return search(root, True)


def alpha_beta(root, stats=None, order=original_order):
    """Alpha-beta 剪枝；默认从左到右，可传入 order(children, maximizing)。"""
    _prepare_stats(stats)

    def search(node, maximizing, alpha, beta):
        _visit(node, stats)
        if not node.children:
            return node.value

        best = float("-inf") if maximizing else float("inf")
        for index, child in enumerate(order(node.children, maximizing)):
            value = search(child, not maximizing, alpha, beta)
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)

            if alpha >= beta:
                # 只统计实际跳过后续子分支的截断次数，不等于省去节点数。
                if stats is not None and index < len(node.children) - 1:
                    stats["cutoffs"] += 1
                break
        return best

    return search(root, True, float("-inf"), float("inf"))
