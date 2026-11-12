"""报告插图：python plot_report_figures.py；图片在 outputs/figures/。

通过跟踪现有算法记录有效访问与剪枝，不另写一套搜索算法。
"""
import inspect
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

import maze
import treasure
from treasure import GRID, POSITIONS, VALUES, entry_cost, GameState
from two_landmark_experiments import build_landmarks, make_heuristic
from greedy_order_experiments import load_distances

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False, 'font.size':11,
                     'savefig.facecolor':'white'})
OUT = Path(__file__).resolve().parent/'outputs/figures'
BLUE, GREEN, RED, INK = '#2563a6', '#167d63', '#bb493c', '#24364b'


def trace_astar(heuristic, larger, source, target):
    start_pos = POSITIONS[source] if isinstance(source,str) else source
    goal_pos = POSITIONS[target] if isinstance(target,str) else target
    visited = []
    filename = inspect.getsourcefile(maze.astar_maze)
    lines, start = inspect.getsourcelines(maze.astar_maze)
    visit_line = next(start+i for i,line in enumerate(lines) if 'stats["visited_nodes"] += 1' in line)
    def trace(frame,event,arg):
        if frame.f_code.co_filename == filename and frame.f_code.co_name == 'astar_maze':
            if event == 'line' and frame.f_lineno == visit_line:
                visited.append(frame.f_locals['current'])
            return trace
    stats = {}
    old = sys.gettrace()
    try:
        sys.settrace(trace)
        path = maze.astar_maze(start_pos,goal_pos,GRID,heuristic=heuristic,
                               move_cost=lambda n:entry_cost(GRID,n),stats=stats,prefer_larger_g=larger)
    finally:
        sys.settrace(old)
    assert len(visited)==stats['visited_nodes']
    assert len(set(visited))==len(visited)
    reference = maze.astar_maze(start_pos,goal_pos,GRID,heuristic=maze.zero_heuristic,move_cost=lambda n:entry_cost(GRID,n))
    assert sum(entry_cost(GRID,n) for n in path[1:])==sum(entry_cost(GRID,n) for n in reference[1:])
    return visited,path


def plot_astar(source='T2', target='T3'):
    tables = build_landmarks()
    methods = [('曼哈顿 · 小 $g$',maze.manhattan,False),
               ('曼哈顿 · 大 $g$',maze.manhattan,True),
               ('曼哈顿＋T2/T3地标 · 大 $g$',make_heuristic(tables,'combined'),True)]
    fig,axes = plt.subplots(1,3,figsize=(12,4.7))
    for ax,(label,h,larger) in zip(axes,methods):
        visited,path = trace_astar(h,larger,source,target)
        for r,row in enumerate(GRID):
            for c,cell in enumerate(row):
                color = '#344050' if cell=='X' else '#dbeaf6' if (r,c) in visited else '#ffffff'
                ax.add_patch(Rectangle((c-.5,r-.5),1,1,facecolor=color,edgecolor='#d1d8df',lw=.8))
                if cell!='X':
                    ax.text(c,r,str(cell),ha='center',va='center',fontsize=9,
                            color=INK,weight='bold' if isinstance(cell,str) else 'normal',zorder=4)
        # 路径稍偏离格心，避免覆盖地形数字。
        ax.plot([p[1]+.18 for p in path],[p[0]+.18 for p in path],color=GREEN,lw=2.3,zorder=3)
        for name in ('T2','T3'):
            r,c=POSITIONS[name]
            ax.add_patch(Rectangle((c-.43,r-.43),.86,.86,fill=False,edgecolor='#c29120',lw=1.7,zorder=5))
        for name in (source,target):
            r,c=POSITIONS[name]
            ax.add_patch(Rectangle((c-.45,r-.45),.9,.9,fill=False,edgecolor=GREEN,lw=2,zorder=5))
        ax.set(xlim=(-.5,6.5),ylim=(6.5,-.5),xticks=range(7),yticks=range(7))
        ax.set_aspect('equal')
        ax.set_title(f'{label}\n访问 {len(visited)} 个节点 · 最优代价 {load_distances()[source][target]}',fontsize=12,pad=11)
        ax.tick_params(length=0,labelsize=9)
        for spine in ax.spines.values(): spine.set_visible(False)
        print(label,'visited=',len(visited),'path=',path)
    fig.suptitle(f'第四题 {source} → {target}：有效访问范围与最优路径',fontsize=16,color=INK,y=.98)
    fig.legend(handles=[Patch(facecolor='#dbeaf6',label='已访问'),Patch(facecolor='white',edgecolor='#d1d8df',label='未访问'),
                        Patch(facecolor='#344050',label='障碍'),Line2D([0],[0],color=GREEN,lw=2,label='最优路径'),
                        Patch(facecolor='none',edgecolor='#c29120',label='地标 T2 / T3')],
               loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.055),fontsize=10)
    fig.subplots_adjust(left=.035,right=.985,top=.78,bottom=.21,wspace=.14)
    note = '目标本身为地标：组合启发此时等于精确剩余距离。' if target in ('T2','T3') else '地标为 T2、T3；组合启发取曼哈顿与地标下界的最大值。'
    fig.text(.5,.018,note,ha='center',fontsize=10,color=INK)
    save(fig,f'astar_{source}_to_{target}')


def trace_game(distances):
    filename = inspect.getsourcefile(treasure.solve_treasure)
    lines,start=inspect.getsourcelines(treasure.solve_treasure)
    cutoff_line=next(start+i for i,line in enumerate(lines) if "stats['cutoffs'] += 1" in line)
    frames,records,cuts={},{},[]
    def trace(frame,event,arg):
        if frame.f_code.co_filename!=filename or frame.f_code.co_name!='search':
            return
        if event=='call':
            parent=frames.get(id(frame.f_back))
            path=parent['path']+(frame.f_back.f_locals['target'],) if parent else ()
            record=dict(path=path,state=frame.f_locals['current'],
                        alpha_in=frame.f_locals['alpha'],beta_in=frame.f_locals['beta'])
            frames[id(frame)]=record
            records[path]=record
        elif event=='line' and frame.f_lineno==cutoff_line:
            local=frame.f_locals
            choices=treasure.order_treasures(local['current'],distances,VALUES,'gain_desc')
            cuts.append(dict(path=frames[id(frame)]['path'],alpha=local['alpha'],beta=local['beta'],
                             skipped=choices[local['index']+1:],best=local['best'],choices=choices))
        elif event=='return':
            frames[id(frame)]['returned']=arg[0]
            frames.pop(id(frame))
        return trace
    stats={}
    old=sys.gettrace()
    try:
        sys.settrace(trace)
        result=treasure.solve_treasure(distances,VALUES,4,pruning=True,order='gain_desc',stats=stats)
    finally:
        sys.settrace(old)
    assert result=={'best_target':'T3','best_value':3} and stats['visited_nodes']==37
    assert len(cuts)==stats['cutoffs']==6 and len(records)==37
    return records,cuts


def box(ax,x,y,text,color=INK,fill='white',width=2.15,height=.7,ls='-'):
    ax.add_patch(Rectangle((x-width/2,y-height/2),width,height,facecolor=fill,edgecolor=color,lw=1.3,ls=ls,zorder=3))
    ax.text(x,y,text,ha='center',va='center',fontsize=10,color=color,zorder=4)


def edge(ax,a,b,label='',color='#8795a5',ls='-'):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color=color,lw=1.2,ls=ls),zorder=1)
    if label: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2,label,ha='center',fontsize=9,color=color)


def plot_pruning():
    distances=load_distances()
    records,cuts=trace_game(distances)
    root=GameState()
    order=treasure.order_treasures(root,distances,VALUES,'gain_desc')
    cut=next(c for c in cuts if len(c['path'])==1)
    print('展示的剪枝事件',cut)
    fig,ax=plt.subplots(figsize=(12,7))
    ax.set(xlim=(0,12),ylim=(0,8))
    ax.axis('off')
    ax.text(.25,7.7,'第四题 H=4：即时收益指导排序，Alpha–Beta 决定剪枝',fontsize=16,color=INK)
    box(ax,6,6.75,'A / MAX\n最终最优值 = 3',fill='#edf5f1',color=GREEN)
    xs=[1.65,4.55,7.45,10.35]
    for i,(target,x) in enumerate(zip(order,xs),1):
        child=treasure.take_treasure(root,target,distances,VALUES)
        exact=treasure.solve_treasure(distances,VALUES,3,state=child)['best_value']
        returned=records[(target,)]['returned']
        gain=VALUES[target]-distances['A'][target]
        edge(ax,(6,6.38),(x,5.55),color=GREEN if target=='T3' else '#8795a5')
        box(ax,x,5.1,f'{i}. A取 {target}，即时收益 {gain}\n完整分支值 {exact}；搜索回传 {returned}',
            color=GREEN if target=='T3' else INK,width=2.65,height=.85)
    ax.text(.25,4.35,'根节点按 T2 → T1 → T3 → T4 搜索。完整分支值另用无剪枝搜索核验；截断回传可能仅为界。',fontsize=10,color=INK)
    target=cut['path'][0]
    record=records[cut['path']]
    ax.text(.25,3.82,f'局部放大：A先取 {target} 后，轮到 B / MIN（其余分支省略）',fontsize=12,color=INK)
    box(ax,6,3.05,f'B / MIN，传入 α = {record["alpha_in"]}\n当前 β = {cut["beta"]}',width=3,color=BLUE,fill='#eef4fa')
    choices=cut['choices']
    for child_target,x in zip(choices,(2,6,10)):
        skipped=child_target in cut['skipped']
        path=cut['path']+(child_target,)
        text=f'B取 {child_target}\n'+('剩余子树不再访问' if skipped else f'后续搜索回传 {records[path]["returned"]}')
        edge(ax,(6,2.68),(x,1.95),color=RED if skipped else BLUE,ls='--' if skipped else '-')
        box(ax,x,1.55,text,color=RED if skipped else BLUE,fill='#fff3f0' if skipped else 'white',ls='--' if skipped else '-')
    ax.text(6,.65,rf'此时 $\beta={cut["beta"]}\leq\alpha={cut["alpha"]}$：后续 B 的回应无需继续搜索。',
            ha='center',fontsize=12,color=RED)
    ax.text(6,.12,'收益降序共访问 37 个节点，原始顺序为 47；两者均返回首步 T3、最优值 3。',ha='center',fontsize=10,color=INK)
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.03)
    save(fig,'gain_order_alpha_beta')


def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/(name+'.png'),dpi=200)
    fig.savefig(OUT/(name+'.svg'))
    plt.close(fig)


def plot_astar_pairs(group=None):
    """四图分开比较排序与启发；第二组是新增非宝藏目标查询。"""
    from matplotlib.patches import Circle
    from treasure_tie_experiments import write_csv
    h = make_heuristic(build_landmarks(),'combined')
    cases = [
        ('B','A',maze.manhattan,False,'曼哈顿 · 小 $g$',23),
        ('B','A',maze.manhattan,True,'曼哈顿 · 大 $g$',14),
        ('T1',(5,2),maze.manhattan,True,'曼哈顿 · 大 $g$',34),
        ('T1',(5,2),h,True,'曼哈顿＋地标 · 大 $g$',18),
    ]
    if group not in (None, 0, 1):
        raise ValueError('group 应为 None（合并）、0（第一组）或 1（第二组）')
    if group is not None:
        cases = cases[group*2:group*2+2]
    fig, axes = plt.subplots(1,4 if group is None else 2,
                             figsize=(18,5.8) if group is None else (9.5,5.8))
    rows=[]
    for index,(ax,case) in enumerate(zip(axes.flat,cases),start=0 if group is None else group*2):
        source,target,heuristic,larger,label,expected=case
        visited,path=trace_astar(heuristic,larger,source,target)
        assert len(visited)==expected
        cost=sum(entry_cost(GRID,n) for n in path[1:])
        for r,row in enumerate(GRID):
            for c,cell in enumerate(row):
                color='#344050' if cell=='X' else '#dbeaf6' if (r,c) in visited else 'white'
                ax.add_patch(Rectangle((c-.5,r-.5),1,1,facecolor=color,edgecolor='#d1d8df',lw=.8))
                if cell!='X':
                    ax.text(c,r,str(cell),ha='center',va='center',fontsize=10,color=INK,
                            weight='bold' if isinstance(cell,str) and not (index < 2 and cell in ('T2','T3')) else 'normal',zorder=4)
        ax.plot([n[1]+.18 for n in path],[n[0]+.18 for n in path],color=GREEN,lw=2.3,zorder=3)
        if index >= 2:
            for name in ('T2','T3'):
                r,c=POSITIONS[name]
                ax.add_patch(Rectangle((c-.43,r-.43),.86,.86,fill=False,edgecolor='#c29120',lw=1.7,zorder=5))
        for point in (source,target):
            r,c=POSITIONS[point] if isinstance(point,str) else point
            ax.add_patch(Rectangle((c-.46,r-.46),.92,.92,fill=False,edgecolor=GREEN,lw=2,zorder=5))
        if isinstance(target,tuple):
            r,c=target
            ax.add_patch(Circle((c,r),.34,fill=False,edgecolor=RED,lw=1.8,zorder=6))
        pair='B → A' if index<2 else 'T1 → (5,2)'
        ax.set_title(f'{pair} | {label}\n访问 {len(visited)} 个节点 · 最优代价 {cost}',fontsize=12,pad=10)
        ax.set(xlim=(-.5,6.5),ylim=(6.5,-.5),xticks=range(7),yticks=range(7))
        ax.set_aspect('equal')
        ax.tick_params(length=0,labelsize=9)
        for spine in ax.spines.values(): spine.set_visible(False)
        rows.append(dict(source=source,target=str(target),heuristic='combined' if index==3 else 'manhattan',
                         tie='large_g' if larger else 'small_g',visited_nodes=len(visited),optimal_cost=cost,
                         path=str(path),visited_cells=str(visited)))
    if group is None:
        fig.suptitle('同一地图，分开观察排序与地标的作用',fontsize=17,color=INK,y=.985)
        fig.text(.265,.89,'第一组：仅改变同 f 排序（23 → 14）',ha='center',fontsize=12,color=INK)
        fig.text(.755,.89,'第二组：固定大 g，仅改变启发函数（34 → 18）',ha='center',fontsize=12,color=INK)
    else:
        title = '第一组：同 f 排序对比（23 → 14）' if group == 0 else '第二组：固定大 g，启发函数对比（34 → 18）'
        fig.suptitle(title,fontsize=16,color=INK,y=.97)
    fig.legend(handles=[Patch(facecolor='#dbeaf6',label='已访问'),Patch(facecolor='white',edgecolor='#d1d8df',label='未访问'),
                        Patch(facecolor='#344050',label='障碍'),Line2D([0],[0],color=GREEN,lw=2,label='最优路径'),
                        Patch(facecolor='none',edgecolor='#c29120',label='地标 T2 / T3')],
               loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.045),fontsize=10)
    fig.subplots_adjust(left=.025,right=.985,top=.76,bottom=.19,wspace=.10)
    name = 'astar_two_pairs' if group is None else ('astar_group1_tie' if group == 0 else 'astar_group2_landmark')
    save(fig,name)
    if group is None:
        write_csv(OUT.parent/'figure_astar_two_pairs.csv',rows)
    for row in rows: print({k:v for k,v in row.items() if k not in ('path','visited_cells')})


if __name__=='__main__':
    plot_astar_pairs()
    plot_astar_pairs(group=0)
    plot_astar_pairs(group=1)
    plot_pruning()
    print('图片已保存到',OUT)
