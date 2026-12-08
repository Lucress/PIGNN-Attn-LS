"""Linear regression vs decision tree on the OPF dispatch (case118, OPFData group 0, no topology perturbation).
Train 13,500 scenarios, test 750 (same split as cost_phys_compare). Targets: Pg of the 5 adjustable generators, total cost, slack-gen Pg, losses.
Inputs: Pd of the 118 buses (and Qd where stated). No repo file modified. Writes results_lin.json + fig_*.png here."""
import os, json, time
import numpy as np
from collections import deque
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV, LogisticRegression
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import load_arrays, out_dir
HERE = out_dir()
D = T = load_arrays()
PDtr, PDte = D['PD_train'].astype(np.float64), D['PD_test'].astype(np.float64)
QDtr, QDte = D['QD_train'].astype(np.float64), D['QD_test'].astype(np.float64)
PGtr, PGte = D['PG_train'].astype(np.float64), D['PG_test'].astype(np.float64)
gen_bus = D['gen_bus']; c1 = T['c1']; c2 = T['c2']
NAVY, BLUE, SKY, GRAY, RED = '#041E42', '#2F586E', '#8C9FB1', '#8A8F94', '#B0364B'
R = {'n_train': len(PDtr), 'n_test': len(PDte)}

def r2(y, p):
    st = ((y - y.mean()) ** 2).sum(); return float(1 - ((y - p) ** 2).sum() / st)

# generators: active = pmax>0 (gen_x col 3), adjustable = interior at least once
gen_x = T['gen_x']
act_g = np.array([g for g in range(len(gen_bus)) if gen_x[g, 3] > 0])
adj_ieee = [25, 66, 69, 89, 103]
adj_g = [int(g) for g in act_g if int(gen_bus[g]) + 1 in adj_ieee]
assert len(adj_g) == 5
def cost_of(PG): return sum(c1[gen_bus[g]] * PG[:, g] + c2[gen_bus[g]] * PG[:, g] ** 2 for g in act_g)
ytr = {f'Pg bus {int(gen_bus[g]) + 1}': PGtr[:, g] for g in adj_g}; yte = {f'Pg bus {int(gen_bus[g]) + 1}': PGte[:, g] for g in adj_g}
ytr['Total cost'] = cost_of(PGtr); yte['Total cost'] = cost_of(PGte)
ytr['Losses'] = PGtr.sum(1) - PDtr.sum(1); yte['Losses'] = PGte.sum(1) - PDte.sum(1)
names = list(ytr)
R['cost_test_mean'] = float(yte['Total cost'].mean()); R['cost_test_std'] = float(yte['Total cost'].std())
print('targets', names, flush=True)

# ---------------- A. models ----------------
tot_tr, tot_te = PDtr.sum(1, keepdims=True), PDte.sum(1, keepdims=True)
A = {}
def add(model, tgt, val): A.setdefault(model, {})[tgt] = val
t0 = time.time()
for tg in names:
    a, b = ytr[tg], yte[tg]
    add('OLS on 118 Pd', tg, r2(b, LinearRegression().fit(PDtr, a).predict(PDte)))
    X2tr, X2te = np.hstack([PDtr, QDtr]), np.hstack([PDte, QDte])
    add('OLS on Pd + Qd', tg, r2(b, LinearRegression().fit(X2tr, a).predict(X2te)))
    add('Ridge on 118 Pd', tg, r2(b, RidgeCV(alphas=np.logspace(-4, 3, 15)).fit(PDtr, a).predict(PDte)))
    add('OLS on total load only', tg, r2(b, LinearRegression().fit(tot_tr, a).predict(tot_te)))
    for dp in (2, 4, 6, 8, 12):
        for msl in (20, 5):
            m = DecisionTreeRegressor(max_depth=dp, min_samples_leaf=msl, random_state=0).fit(PDtr, a)
            add(f'Tree depth {dp}, leaf>={msl}', tg, r2(b, m.predict(PDte)))
            if msl == 20: A.setdefault('_leaves', {})[f'depth {dp}'] = int(m.get_n_leaves())
    add('Tree on total load only (depth 8)', tg, r2(b, DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=0).fit(tot_tr, a).predict(tot_te)))
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.33, n_jobs=-1, random_state=0).fit(PDtr, a)
    add('Random forest (200 trees)', tg, r2(b, rf.predict(PDte)))
    gb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1, max_depth=3, random_state=0).fit(PDtr, a)
    add('Gradient boosting (depth 3, 500 it.)', tg, r2(b, gb.predict(PDte)))
    gs = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.1, max_depth=1, random_state=0).fit(PDtr, a)
    add('Gradient boosting stumps (additive, 1000 it.)', tg, r2(b, gs.predict(PDte)))
    print(tg, f'{time.time() - t0:.0f}s', flush=True)
R['A_r2_test'] = A
# leaves curve
leaf_grid = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
curve = {}
for tg in names:
    cv = []
    for L in leaf_grid:
        m = DecisionTreeRegressor(max_leaf_nodes=L, min_samples_leaf=5, random_state=0).fit(PDtr, ytr[tg])
        cv.append(r2(yte[tg], m.predict(PDte)))
    curve[tg] = cv
R['leaf_grid'] = leaf_grid; R['leaf_curve_r2'] = curve
need = {}
for tg in names:
    lin = A['OLS on 118 Pd'][tg]
    k = next((L for L, v in zip(leaf_grid, curve[tg]) if v >= lin - 0.01), None)
    need[tg] = dict(ols=lin, leaves_to_reach_within_0p01=k, tree_r2_at_2048=curve[tg][-1])
R['leaves_needed'] = need

# ---------------- B. rules of the regression ----------------
# topology -> hop distance
N = 118; adj = [[] for _ in range(N)]
for e in (T['line_ei'], T['trf_ei']):
    for u, v in zip(e[0], e[1]):
        adj[int(u)].append(int(v)); adj[int(v)].append(int(u))
def bfs(s):
    d = [-1] * N; d[s] = 0; q = deque([s])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if d[w] < 0: d[w] = d[u] + 1; q.append(w)
    return np.array(d)
B = {}
coefs = {}
for g in adj_g:
    tg = f'Pg bus {int(gen_bus[g]) + 1}'; gb_ = int(gen_bus[g])
    lin = LinearRegression().fit(PDtr, ytr[tg]); c = lin.coef_; coefs[tg] = c
    hops = bfs(gb_)
    order = np.argsort(-np.abs(c))[:10]
    top = [dict(load_bus_ieee=int(j) + 1, coef=float(c[j]), hops_to_gen=int(hops[j])) for j in order]
    # variance explained: total load only vs 118 loads
    r_tot = A['OLS on total load only'][tg]; r_all = A['OLS on 118 Pd'][tg]
    # |coef| by hop
    byhop = {}
    for h in range(int(hops.max()) + 1):
        msk = hops == h
        if msk.any(): byhop[h] = dict(n=int(msk.sum()), mean_coef=float(c[msk].mean()), mean_abs_coef=float(np.abs(c[msk]).mean()), sum_coef=float(c[msk].sum()))
    own = float(c[gb_])
    B[tg] = dict(sum_coef=float(c.sum()), own_bus_coef=own, n_pos=int((c > 0.01).sum()), n_neg=int((c < -0.01).sum()), top10=top, by_hop=byhop,
                 r2_total_load_only=r_tot, r2_118_loads=r_all, r2_gain_from_detail=r_all - r_tot,
                 spearman_abs_coef_vs_hops=float(__import__('scipy.stats', fromlist=['spearmanr']).spearmanr(np.abs(c), hops)[0]))
# slack gen and losses: sum of coefficients for losses; for the 5 adjustable the sum of sums
lin_loss = LinearRegression().fit(PDtr, ytr['Losses'])
B['Losses'] = dict(sum_coef=float(lin_loss.coef_.sum()), r2=A['OLS on 118 Pd']['Losses'], mean_loss_pu=float(ytr['Losses'].mean()), std_loss_pu=float(ytr['Losses'].std()),
                   mean_total_load_pu=float(PDtr.sum(1).mean()))
S = sum(B[f'Pg bus {i}']['sum_coef'] for i in adj_ieee)
B['sum_of_sums_adjustable'] = float(S)
B['total_load_train_mean_pu'] = float(PDtr.sum(1).mean()); B['total_load_train_std_pu'] = float(PDtr.sum(1).std())
# share of the load change absorbed by each adjustable gen (coef on total load only) + merit order
tot_lin = {}
for g in adj_g:
    tg = f'Pg bus {int(gen_bus[g]) + 1}'
    m = LinearRegression().fit(tot_tr, ytr[tg]); tot_lin[tg] = dict(slope_per_total_load=float(m.coef_[0]), c1=float(c1[gen_bus[g]]), pmax_pu=float(gen_x[g, 3]))
B['total_load_slopes'] = tot_lin
R['B_rules'] = B
# correlation of the 118 loads: how much of total load variance is shared (are loads co-moving?)
Pc = np.corrcoef(PDtr.T); R['loads_mean_offdiag_corr'] = float((Pc.sum() - N) / (N * (N - 1)))

# ---------------- C. cost ----------------
C = {}
cost_tr, cost_te = ytr['Total cost'], yte['Total cost']
# fixed part: gens always at Pmax / Pmin (detected from the training solutions)
fixed_pmax = [g for g in act_g if np.all(PGtr[:, g] >= gen_x[g, 3] - 1e-3)]
cost_fixed_te = sum(c1[gen_bus[g]] * PGte[:, g] + c2[gen_bus[g]] * PGte[:, g] ** 2 for g in fixed_pmax)
adj_cost_te = sum(c1[gen_bus[g]] * PGte[:, g] + c2[gen_bus[g]] * PGte[:, g] ** 2 for g in adj_g)
C['mean_cost'] = float(cost_te.mean()); C['std_cost'] = float(cost_te.std())
C['fixed_pmax_gens_cost_mean'] = float(cost_fixed_te.mean()); C['fixed_share'] = float(cost_fixed_te.mean() / cost_te.mean())
C['adjustable_gens_cost_mean'] = float(adj_cost_te.mean()); C['adjustable_share'] = float(adj_cost_te.mean() / cost_te.mean())
C['adjustable_cost_std'] = float(adj_cost_te.std()); C['fixed_cost_std'] = float(cost_fixed_te.std())
lt = LinearRegression().fit(tot_tr, cost_tr); C['cost_vs_total_load'] = dict(r2_test=r2(cost_te, lt.predict(tot_te)), slope=float(lt.coef_[0]), intercept=float(lt.intercept_))
la = LinearRegression().fit(PDtr, cost_tr); pa = la.predict(PDte)
C['cost_vs_118_loads'] = dict(r2_test=r2(cost_te, pa), rmse=float(np.sqrt(((cost_te - pa) ** 2).mean())), rel_rmse=float(np.sqrt(((cost_te - pa) ** 2).mean()) / cost_te.mean()))
# quadratic in total load
q = np.hstack([tot_tr, tot_tr ** 2]); qte = np.hstack([tot_te, tot_te ** 2])
C['cost_quadratic_total_load_r2'] = r2(cost_te, LinearRegression().fit(q, cost_tr).predict(qte))
# residual: where?
C['cost_residual_std_pct_of_mean'] = float((cost_te - pa).std() / cost_te.mean() * 100)
# marginal cost of one more pu of total load
C['marginal_cost_per_pu_load'] = float(lt.coef_[0])
# curvature: slopes in load terciles
qs = np.quantile(tot_tr[:, 0], [0, 1 / 3, 2 / 3, 1]); sl = []
for i in range(3):
    mk = (tot_tr[:, 0] >= qs[i]) & (tot_tr[:, 0] <= qs[i + 1])
    sl.append(float(LinearRegression().fit(tot_tr[mk], cost_tr[mk]).coef_[0]))
C['slope_by_load_tercile'] = sl
R['C_cost'] = C
# fail case: Pg bus 66 (interior 6% of the time)
F = {}
tg = 'Pg bus 66'; g66 = [g for g in adj_g if int(gen_bus[g]) + 1 == 66][0]
inter_tr = PGtr[:, g66] > 1e-3; inter_te = PGte[:, g66] > 1e-3
F['frac_interior_train'] = float(inter_tr.mean()); F['frac_interior_test'] = float(inter_te.mean())
F['n_interior_train'] = int(inter_tr.sum()); F['n_interior_test'] = int(inter_te.sum())
# oracle regime: OLS on interior samples, 0 elsewhere
lo = LinearRegression().fit(PDtr[inter_tr], PGtr[inter_tr, g66]); p_or = np.where(inter_te, lo.predict(PDte), 0.0)
F['r2_ols_global'] = A['OLS on 118 Pd'][tg]; F['r2_oracle_regime_ols'] = r2(yte[tg], p_or)
F['r2_ols_within_interior_test'] = r2(PGte[inter_te, g66], lo.predict(PDte[inter_te]))
# learned regime: classifier on loads (GBM) then OLS
from sklearn.ensemble import HistGradientBoostingClassifier
clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(PDtr, inter_tr)
pr = clf.predict(PDte); F['regime_classifier_accuracy'] = float((pr == inter_te).mean()); F['regime_classifier_recall_interior'] = float(((pr == 1) & inter_te).sum() / max(inter_te.sum(), 1))
p_lr = np.where(pr, lo.predict(PDte), 0.0); F['r2_learned_regime_ols'] = r2(yte[tg], p_lr)
# hinge: max(0, linear)
lt_ = LinearRegression().fit(PDtr, PGtr[:, g66]); F['r2_clipped_ols'] = r2(yte[tg], np.clip(lt_.predict(PDte), 0, None))
# model tree: small tree for regime (leaves<=8) + OLS per leaf, all 5 targets + cost
def model_tree(a, b, leaves):
    t = DecisionTreeRegressor(max_leaf_nodes=leaves, min_samples_leaf=50, random_state=0).fit(PDtr, a)
    lt_tr, lt_te = t.apply(PDtr), t.apply(PDte); p = np.zeros(len(b))
    for l in np.unique(lt_te):
        m = lt_tr == l
        if m.sum() > 150: p[lt_te == l] = LinearRegression().fit(PDtr[m], a[m]).predict(PDte[lt_te == l])
        else: p[lt_te == l] = LinearRegression().fit(PDtr, a).predict(PDte[lt_te == l])
    return r2(b, p)
F['model_tree_r2'] = {tg_: {f'{L} leaves': model_tree(ytr[tg_], yte[tg_], L) for L in (2, 4, 8)} for tg_ in names}
R['F_fail_bus66'] = F

json.dump(R, open(os.path.join(HERE, 'results_lin.json'), 'w'), indent=1)

# ---------------- figures ----------------
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
# fig1: R2 vs leaves
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for tg, col in (('Pg bus 25', NAVY), ('Pg bus 69', BLUE), ('Pg bus 89', SKY), ('Pg bus 103', GRAY), ('Total cost', RED)):
    ax[0].plot(leaf_grid, curve[tg], marker='o', ms=4, color=col, label=tg)
    ax[0].axhline(A['OLS on 118 Pd'][tg], color=col, ls=':', lw=1)
ax[0].set_xscale('log', base=2); ax[0].set_xlabel('Number of leaves of the tree'); ax[0].set_ylabel('R² on 750 test scenarios'); ax[0].set_ylim(-0.05, 1.03)
ax[0].set_title('Tree (solid) vs linear regression (dotted)'); ax[0].legend(frameon=False, fontsize=9, loc='lower right')
mods = ['Tree depth 4, leaf>=20', 'Tree depth 8, leaf>=5', 'Random forest (200 trees)', 'Gradient boosting (depth 3, 500 it.)', 'OLS on total load only', 'OLS on 118 Pd']
lab = ['Tree\ndepth 4', 'Tree\ndepth 8', 'Random\nforest', 'Gradient\nboosting', 'Linear\n(total load)', 'Linear\n(118 loads)']
vals = [np.mean([A[m][tg] for tg in names[:5]]) for m in mods]
ax[1].bar(range(len(mods)), vals, color=[SKY, SKY, SKY, SKY, BLUE, NAVY]); ax[1].set_xticks(range(len(mods))); ax[1].set_xticklabels(lab, fontsize=9)
for i, v in enumerate(vals): ax[1].text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)
ax[1].set_ylabel('Mean R² over the 5 adjustable generators'); ax[1].set_ylim(0, 1.1); ax[1].set_title('Mean over the five adjustable generators')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_r2_tree_vs_linear.png'), dpi=160); plt.close()
# fig2: coefficients vs hops
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for g, col in zip(adj_g, (NAVY, BLUE, SKY, GRAY, RED)):
    tg = f'Pg bus {int(gen_bus[g]) + 1}'; hops = bfs(int(gen_bus[g])); c = coefs[tg]
    ax[0].scatter(hops + np.random.RandomState(0).uniform(-0.15, 0.15, N), c, s=10, color=col, alpha=0.7, label=tg)
ax[0].axhline(0, color='k', lw=0.5); ax[0].set_xlabel('Hops between the load bus and the generator'); ax[0].set_ylabel('MW of Pg per MW of load')
ax[0].set_title('Coefficient of each load in each generator'); ax[0].legend(frameon=False, fontsize=8)
for g, col in zip(adj_g, (NAVY, BLUE, SKY, GRAY, RED)):
    tg = f'Pg bus {int(gen_bus[g]) + 1}'; bh = B[tg]['by_hop']; hs = sorted(bh)
    ax[1].plot(hs, [bh[h]['mean_abs_coef'] for h in hs], marker='o', ms=4, color=col, label=tg)
ax[1].set_xlabel('Hops between the load bus and the generator'); ax[1].set_ylabel('Mean |coefficient|'); ax[1].set_title('Average |coefficient| by hop distance')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_coefficients_vs_hops.png'), dpi=160); plt.close()
# fig3: cost vs total load
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(tot_te[:, 0], cost_te / 1e3, s=6, color=SKY, label='OPF solution (test)')
xs = np.linspace(tot_te.min(), tot_te.max(), 100)[:, None]
ax[0].plot(xs[:, 0], lt.predict(xs) / 1e3, color=NAVY, lw=2, label=f'Linear in total load (R² = {C["cost_vs_total_load"]["r2_test"]:.3f})')
ts = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0).fit(tot_tr, cost_tr)
ax[0].plot(xs[:, 0], ts.predict(xs) / 1e3, color=RED, lw=1.5, label=f'Tree depth 4 on total load (R² = {r2(cost_te, ts.predict(tot_te)):.3f})')
ax[0].set_xlabel('Total load (pu, 1 pu = 100 MW)'); ax[0].set_ylabel('Cost (thousand)'); ax[0].legend(frameon=False, fontsize=9); ax[0].set_title('Cost vs total load')
ax[1].bar(['Fixed part\n(10 gens at Pmax)', 'Adjustable part\n(5 gens)'], [C['fixed_share'] * 100, C['adjustable_share'] * 100], color=[SKY, NAVY])
ax[1].set_ylabel('Share of the mean cost (%)'); ax[1].set_title('Where the cost comes from')
for i, v in enumerate([C['fixed_share'] * 100, C['adjustable_share'] * 100]): ax[1].text(i, v + 1, f'{v:.0f}%', ha='center')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_cost_vs_load.png'), dpi=160); plt.close()
print('done', flush=True)
