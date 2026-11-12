"""第四题：即时收益排序与完全贪心。python greedy_order_experiments.py。"""
import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from treasure import VALUES, GameState, take_treasure, solve_treasure, order_treasures
from treasure_tie_experiments import write_csv


def load_distances():
    path = Path(__file__).resolve().parent/'outputs/question4_distances.csv'
    with path.open(encoding='utf-8-sig') as f:
        return {r['source']: {t:int(d) for t,d in r.items() if t!='source'}
                for r in csv.DictReader(f)}


def greedy_play(distances, depth):
    """双方轮流按自身净收益贪心，不展开对手回应树。"""
    state = GameState()
    sequence = []
    for _ in range(depth):
        if not state.remaining:
            break
        target = order_treasures(state, distances, VALUES, 'gain_desc')[0]
        sequence.append(f'{state.player}:{target}')
        state = take_treasure(state,target,distances,VALUES)
    return state, sequence


def run(repeats=20):
    distances = load_distances()
    methods = [('minimax','original',False), ('alpha_beta','original',True),
               ('alpha_beta','gain_desc',True), ('alpha_beta','gain_asc',True)]
    results, greedy_rows = [], []
    for depth, expected in [(2,('T2',-1)),(4,('T3',3))]:
        records = {}
        baseline = None
        for name,order,pruning in methods:
            stats = {}
            result = solve_treasure(distances,VALUES,depth,pruning=pruning,order=order,stats=stats)
            assert (result['best_target'],result['best_value']) == expected
            if baseline is None:
                baseline = stats['visited_nodes']
            records[name,order] = dict(depth=depth,algorithm=name,order=order,**result,**stats,
                                       saved_nodes=baseline-stats['visited_nodes'],
                                       reduction_ratio=(baseline-stats['visited_nodes'])/baseline)
        times = {key:[] for key in records}
        for repeat in range(repeats):
            offset = repeat % len(methods)
            for name,order,pruning in methods[offset:]+methods[:offset]:
                started = perf_counter_ns()
                result = solve_treasure(distances,VALUES,depth,pruning=pruning,order=order,stats={})
                elapsed = (perf_counter_ns()-started)/1000
                assert (result['best_target'],result['best_value']) == expected
                times[name,order].append(elapsed)
        for key,row in records.items():
            row.update(median_us=median(times[key]),repeats=repeats)
            results.append(row)
            print(row)
        state, sequence = greedy_play(distances,depth)
        first = sequence[0].split(':')[1]
        child = take_treasure(GameState(),first,distances,VALUES)
        # 仅评估贪心首步，此后双方最优，不混淆为完整贪心策略保证。
        forced = solve_treasure(distances,VALUES,depth-1,state=child)['best_value']
        greedy_times = []
        for _ in range(repeats):
            started = perf_counter_ns()
            greedy_play(distances,depth)
            greedy_times.append((perf_counter_ns()-started)/1000)
        row = dict(depth=depth,first_target=first,score_a=state.score_a,score_b=state.score_b,
                   selfplay_utility=state.utility,sequence=' -> '.join(sequence),
                   first_move_minimax_value=forced,optimal_minimax_value=expected[1],
                   median_us=median(greedy_times),repeats=repeats)
        greedy_rows.append(row)
        print('greedy',row)
    output = Path(__file__).resolve().parent/'outputs'
    write_csv(output/'question4_gain_order_summary.csv',results)
    write_csv(output/'question4_greedy_summary.csv',greedy_rows)
    return results,greedy_rows


if __name__=='__main__':
    run()
