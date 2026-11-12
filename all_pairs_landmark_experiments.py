"""第四题地图非地标端点穷举：python all_pairs_landmark_experiments.py。"""
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from maze import astar_maze, manhattan
from treasure import GRID, entry_cost
from two_landmark_experiments import LANDMARKS, build_landmarks, make_heuristic, distances_from, neighbors
from treasure_tie_experiments import write_csv


def search(source,target,heuristic):
    stats={}
    path=astar_maze(source,target,GRID,heuristic=heuristic,
                    move_cost=lambda n:entry_cost(GRID,n),prefer_larger_g=True,stats=stats)
    return path,stats['visited_nodes']


def run(repeats=20):
    endpoints=[(r,c) for r,row in enumerate(GRID) for c,cell in enumerate(row)
               if cell!='X' and (r,c) not in LANDMARKS.values()]
    pairs=[(s,t) for s in endpoints for t in endpoints if s!=t]
    preprocessing_stats={}
    tables=build_landmarks(stats=preprocessing_stats)
    landmark_h=make_heuristic(tables,'landmark')
    h=make_heuristic(tables,'combined')
    truth={t:distances_from(t,True) for t in endpoints}
    # 真值校验不参与计时；遍历所有目标及所有可通行节点和边。
    for target in endpoints:
        for n,d in truth[target].items():
            assert 0<=h(n,target)<=d
            for nxt in neighbors(n):
                assert h(n,target)<=entry_cost(GRID,nxt)+h(nxt,target)
    rows=[]
    for source,target in pairs:
        p0,n0=search(source,target,manhattan)
        p1,n1=search(source,target,h)
        expected=truth[target].get(source,float('inf'))
        cost0=sum(entry_cost(GRID,n) for n in p0[1:]) if p0 else float('inf')
        cost1=sum(entry_cost(GRID,n) for n in p1[1:]) if p1 else float('inf')
        assert cost0==cost1==expected
        rows.append(dict(source_row=source[0],source_col=source[1],target_row=target[0],target_col=target[1],
                         target_entry_cost=entry_cost(GRID,target),optimal_cost=expected,
                         manhattan_visited=n0,combined_visited=n1,saved_nodes=n0-n1,
                         reduction_ratio=(n0-n1)/n0,
                         manhattan_start_h=manhattan(source,target),combined_start_h=h(source,target)))
    # 起点估值精确只是一个可检验特征，不等于已直接查得整个查询答案。
    for row in rows:
        source=(row['source_row'],row['source_col'])
        target=(row['target_row'],row['target_col'])
        exact=row['optimal_cost']
        lh=landmark_h(source,target)
        tight=[]
        for name in LANDMARKS:
            if tables[0][name][target]-tables[0][name][source]==exact:
                tight.append(name+':forward_difference')
            if tables[1][name][source]-tables[1][name][target]==exact:
                tight.append(name+':reverse_difference')
        row.update(direct_landmark_endpoint=(source in LANDMARKS.values() or target in LANDMARKS.values()),
                   landmark_start_h=lh,exact_landmark_terms=';'.join(tight),
                   root_category=('already_exact' if row['manhattan_start_h']==exact else
                                  'landmark_makes_exact' if row['combined_start_h']==exact else
                                  'still_underestimates'))
    measurements={mode:[] for mode in ('manhattan','combined')}
    preprocessing=[]
    for iteration in range(repeats):
        start=perf_counter_ns()
        tables=build_landmarks()
        prep=(perf_counter_ns()-start)/1000
        preprocessing.append(prep)
        combined=make_heuristic(tables,'combined')
        methods=[('manhattan',manhattan),('combined',combined)]
        if iteration%2: methods.reverse()
        for mode,heuristic in methods:
            start=perf_counter_ns()
            for source,target in pairs:
                search(source,target,heuristic)
            batch=(perf_counter_ns()-start)/1000
            measurements[mode].append((batch,batch+(prep if mode=='combined' else 0)))
    wins=sum(r['saved_nodes']>0 for r in rows)
    ties=sum(r['saved_nodes']==0 for r in rows)
    losses=len(rows)-wins-ties
    total0=sum(r['manhattan_visited'] for r in rows)
    total1=sum(r['combined_visited'] for r in rows)
    best_abs=max(rows,key=lambda r:r['saved_nodes'])
    best_rel=max(rows,key=lambda r:r['reduction_ratio'])
    unit=[r for r in rows if r['target_entry_cost']==1]
    heavy=[r for r in rows if r['target_entry_cost']>1]
    summary=[dict(endpoints=len(endpoints),queries=len(pairs),improved_queries=wins,
                  tied_queries=ties,worse_queries=losses,improved_ratio=wins/len(pairs),
                  manhattan_total_visited=total0,combined_total_visited=total1,
                  total_reduction_ratio=(total0-total1)/total0,
                  unit_cost_goal_queries=len(unit),unit_cost_goal_improved=sum(r['saved_nodes']>0 for r in unit),
                  high_cost_goal_queries=len(heavy),high_cost_goal_improved=sum(r['saved_nodes']>0 for r in heavy),
                  preprocessing_median_us=median(preprocessing),
                  manhattan_batch_median_us=median(t[0] for t in measurements['manhattan']),
                  combined_batch_median_us=median(t[0] for t in measurements['combined']),
                  combined_total_median_us=median(t[1] for t in measurements['combined']),repeats=repeats)]
    improved=[r for r in rows if r['saved_nodes']>0]
    summary[0].update(preprocessing_search_calls=preprocessing_stats['search_calls'],
                      preprocessing_visited_nodes=preprocessing_stats['visited_nodes'],
                      combined_total_with_preprocessing=total1+preprocessing_stats['visited_nodes'],
                      reduction_with_preprocessing=(total0-total1-preprocessing_stats['visited_nodes'])/total0,
                      improved_direct_endpoint=sum(r['direct_landmark_endpoint'] for r in improved))
    for category in ('already_exact','landmark_makes_exact','still_underestimates'):
        group=[r for r in improved if r['root_category']==category]
        summary[0][category+'_improved_count']=len(group)
        summary[0][category+'_saved_nodes']=sum(r['saved_nodes'] for r in group)
    output=Path(__file__).resolve().parent/'outputs'
    forward, backward = tables
    distance_rows = [dict(landmark=name,row=node[0],col=node[1],
                          from_landmark=forward[name][node],to_landmark=backward[name][node])
                     for name in LANDMARKS for node in sorted(forward[name])]
    write_csv(output/'question4_two_landmark_distances.csv',distance_rows)
    write_csv(output/'question4_all_pairs_landmark_queries.csv',rows)
    write_csv(output/'question4_all_pairs_landmark_summary.csv',summary)
    write_csv(output/'question4_landmark_improvement_sources.csv',improved)
    print(summary[0])
    print('绝对减少最多',best_abs)
    print('相对减少最多',best_rel)
    return rows,summary[0],best_abs,best_rel


if __name__=='__main__':
    run()
