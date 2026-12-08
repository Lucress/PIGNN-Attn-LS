"""(a) graph-aware features for the tree, (b) readable tree rules vs regression coefficients, (c) figures.
All fits use ONLY the OPF solution (loads -> Pg / cost of the optimal solution, OPFData case118 train 13,500), evaluated on the 750 test scenarios."""
import os, json
import numpy as np
from collections import deque
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree
from sklearn.linear_model import LinearRegression
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_arrays, out_dir
HERE = out_dir()
D = T = load_arrays()
PDtr, PDte = D['PD_train'].astype(float), D['PD_test'].astype(float); PGtr, PGte = D['PG_train'].astype(float), D['PG_test'].astype(float)
gb = D['gen_bus']; c1, c2 = T['c1'], T['c2']; gx = T['gen_x']; N = 118
act = [g for g in range(len(gb)) if gx[g, 3] > 0]
cost = lambda PG: sum(c1[gb[g]] * PG[:, g] + c2[gb[g]] * PG[:, g] ** 2 for g in act)
adj_ieee = [25, 66, 69, 89, 103]; adj_g = [g for g in act if int(gb[g]) + 1 in adj_ieee]
tg = {f'Pg bus {int(gb[g]) + 1}': (PGtr[:, g], PGte[:, g]) for g in adj_g}; tg['Total cost'] = (cost(PGtr), cost(PGte))
r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
adj = [[] for _ in range(N)]
for e in (T['line_ei'], T['trf_ei']):
    for u, v in zip(e[0], e[1]): adj[int(u)].append(int(v)); adj[int(v)].append(int(u))
def bfs(s):
    d = [-1] * N; d[s] = 0; q = deque([s])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if d[w] < 0: d[w] = d[u] + 1; q.append(w)
    return np.array(d)
gen_buses = [int(gb[g]) for g in adj_g]; DIST = {b: bfs(b) for b in gen_buses}
# zones: each bus assigned to the nearest adjustable generator (ties -> first)
dm = np.stack([DIST[b] for b in gen_buses], 1); zone = dm.argmin(1)

def feats(PD, hmax=4, with_zone=True):
    cols, nm = [], []
    for b in gen_buses:
        for h in range(1, hmax + 1):
            m = DIST[b] <= h; cols.append(PD[:, m].sum(1)); nm.append(f'load within {h} hop(s) of gen {b + 1}')
    cols.append(PD.sum(1)); nm.append('total load')
    if with_zone:
        for z, b in enumerate(gen_buses): cols.append(PD[:, zone == z].sum(1)); nm.append(f'zone load of gen {b + 1}')
    return np.stack(cols, 1), nm
Ftr4, nm4 = feats(PDtr, 4); Fte4, _ = feats(PDte, 4)
Ftr8, nm8 = feats(PDtr, 8); Fte8, _ = feats(PDte, 8)
sets = {'raw: 118 loads': (PDtr, PDte, [f'Pd bus {j + 1}' for j in range(N)]),
        'neighbourhood sums (<=1..4 hops, total, zones)': (Ftr4, Fte4, nm4),
        'neighbourhood sums (<=1..8 hops, total, zones)': (Ftr8, Fte8, nm8),
        'raw + neighbourhood (<=1..4 hops)': (np.hstack([PDtr, Ftr4]), np.hstack([PDte, Fte4]), [f'Pd bus {j + 1}' for j in range(N)] + nm4)}
R = {'zone_sizes': {f'gen {b + 1}': int((zone == z).sum()) for z, b in enumerate(gen_buses)}}
grid = [2, 4, 8, 16, 32, 64, 128, 256]
curves = {}; best = {}
for tgn, (a, b) in tg.items():
    curves[tgn] = {}
    for sn, (Xa, Xb, _) in sets.items():
        cv = [r2(b, DecisionTreeRegressor(max_leaf_nodes=L, min_samples_leaf=5, random_state=0).fit(Xa, a).predict(Xb)) for L in grid]
        curves[tgn][sn] = cv
    curves[tgn]['linear regression (118 loads)'] = r2(b, LinearRegression().fit(PDtr, a).predict(PDte))
    curves[tgn]['linear regression (neighbourhood sums <=1..4)'] = r2(b, LinearRegression().fit(Ftr4, a).predict(Fte4))
R['grid_leaves'] = grid; R['curves'] = curves
# depth-4 numbers (as in the slides)
d4 = {}
for tgn, (a, b) in tg.items():
    d4[tgn] = {sn: r2(b, DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0).fit(Xa, a).predict(Xb)) for sn, (Xa, Xb, _) in sets.items()}
R['depth4_r2'] = d4

# (b) readable rules on the TRUTH
RULES = {}
std = PDtr.std(0)
for tgn in ('Pg bus 25', 'Pg bus 69', 'Pg bus 89', 'Total cost'):
    a, b = tg[tgn]
    t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0).fit(PDtr, a)
    txt = export_text(t, feature_names=[f'Pd{j + 1}' for j in range(N)], decimals=3)
    t4 = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0).fit(PDtr, a)
    used = t4.tree_.feature[t4.tree_.feature >= 0]; thr = t4.tree_.threshold[t4.tree_.feature >= 0]
    imp = t4.feature_importances_; top_imp = np.argsort(-imp)[:10]
    lin = LinearRegression().fit(PDtr, a); impact = np.abs(lin.coef_) * std      # effect of a one-sigma change of that load
    top_lin = np.argsort(-impact)[:10]
    RULES[tgn] = dict(rules_depth3=txt, depth4_n_leaves=int(t4.get_n_leaves()), depth4_distinct_buses_used=int(len(set(used.tolist()))),
                      depth4_buses_used_ieee=sorted(set(int(u) + 1 for u in used)), depth4_top_importance=[(int(j) + 1, float(imp[j])) for j in top_imp],
                      regression_top_by_sigma_impact=[(int(j) + 1, float(impact[j]), float(lin.coef_[j])) for j in top_lin],
                      overlap_top10_tree_vs_regression=int(len(set((top_imp + 1).tolist()) & set((top_lin + 1).tolist()))),
                      depth4_tree_r2=r2(b, t4.predict(PDte)), root_split=dict(bus=int(t4.tree_.feature[0]) + 1, threshold=float(t4.tree_.threshold[0])),
                      root_bus_load_mean_std=[float(PDtr[:, t4.tree_.feature[0]].mean()), float(std[t4.tree_.feature[0]])],
                      leaf_value_range_depth4=[float(a_) for a_ in (t4.tree_.value[t4.tree_.feature < 0].min(), t4.tree_.value[t4.tree_.feature < 0].max())],
                      sigma_impact_sum_all_buses=float(impact.sum()), sigma_impact_top1_share=float(impact[top_lin[0]] / impact.sum()))
R['rules_truth'] = RULES
json.dump(R, open(os.path.join(HERE, 'results_rules.json'), 'w'), indent=1, default=float)
with open(os.path.join(HERE, 'tree_rules_depth3.txt'), 'w', encoding='utf8') as f:
    for k, v in RULES.items(): f.write(f'===== {k} (R2 depth-4 test {v["depth4_tree_r2"]:.3f}) =====\n{v["rules_depth3"]}\n')

# (c) figures
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
NAVY, BLUE, SKY, GRAY, RED = '#041E42', '#2F586E', '#8C9FB1', '#8A8F94', '#B0364B'
fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
cols = {'raw: 118 loads': GRAY, 'neighbourhood sums (<=1..4 hops, total, zones)': BLUE, 'neighbourhood sums (<=1..8 hops, total, zones)': NAVY, 'raw + neighbourhood (<=1..4 hops)': SKY}
for ax, tgn in zip(axs, ('Pg bus 25', 'Pg bus 89', 'Total cost')):
    for sn, cv in curves[tgn].items():
        if isinstance(cv, list): ax.plot(grid, cv, marker='o', ms=3, color=cols[sn], label=sn.replace('<=', '≤'))
    ax.axhline(curves[tgn]['linear regression (118 loads)'], color=RED, ls=':', label='linear regression (118 loads)')
    ax.set_xscale('log', base=2); ax.set_title(tgn); ax.set_xlabel('Number of leaves'); ax.set_ylim(-0.05, 1.03)
axs[0].set_ylabel('R² on 750 test scenarios'); axs[0].legend(frameon=False, fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_tree_features_curve.png'), dpi=160); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0).fit(PDtr, tg['Pg bus 25'][0])
plot_tree(t, feature_names=[f'Pd bus {j + 1}' for j in range(N)], filled=True, rounded=True, impurity=False, precision=2, fontsize=7, ax=axs[0]); axs[0].set_title('Tree depth 3 on the optimal solution: Pg bus 25 (pu)')
tn = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0).fit(Ftr4, tg['Pg bus 25'][0])
plot_tree(tn, feature_names=nm4, filled=True, rounded=True, impurity=False, precision=2, fontsize=6, ax=axs[1]); axs[1].set_title('Same, with neighbourhood-sum features')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_tree_depth3.png'), dpi=150); plt.close()
print(json.dumps(d4, indent=1)); print(json.dumps({k: R['curves'][k] for k in ('Pg bus 25', 'Total cost')}, indent=0, default=float)[:2500])
for k, v in RULES.items(): print(k, v['depth4_tree_r2'], v['depth4_distinct_buses_used'], v['overlap_top10_tree_vs_regression'], v['root_split'], v['sigma_impact_top1_share'])
