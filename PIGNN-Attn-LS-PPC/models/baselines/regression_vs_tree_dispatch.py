import numpy as np, json, os
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from common import load_arrays, out_dir
D = T = load_arrays()
print('D', {k: D[k].shape for k in D.files})
print('T', {k: T[k].shape for k in T.files})

gx = T['gen_x']; act = np.array([g for g in range(54) if gx[g, 3] > 0])
gb = D['gen_bus']
c1 = T['c1'][gb]; c2 = T['c2'][gb]
Xtr, Xte = D['PD_train'], D['PD_test']
Ytr, Yte = D['PG_train'], D['PG_test']

def cost(P):  # P in pu, shape (n,54)
    return (c2[None, :] * P ** 2 + c1[None, :] * P).sum(1)

ct = cost(Yte); print('true cost mean', ct.mean(), 'std', ct.std())

def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

res = {}
# linear regression (OLS on 118 loads)
lin = LinearRegression().fit(Xtr, Ytr); Pl = lin.predict(Xte)
# tree depth 4, one tree per generator (only adjustable ones vary); constants elsewhere
Pt = np.tile(Ytr.mean(0), (len(Xte), 1))
for g in act:
    if Ytr[:, g].std() > 1e-9:
        t = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0).fit(Xtr, Ytr[:, g]); Pt[:, g] = t.predict(Xte)
for name, P in [('regression', Pl), ('tree depth 4', Pt)]:
    e = np.abs(P - Yte)[:, act] * 100
    sq = ((P - Yte)[:, act] * 100) ** 2
    cp = cost(P)
    rel = (cp - ct) / ct * 100
    r = dict(dispatch_mean_MW=float(e.mean()), dispatch_median_MW=float(np.median(e)), dispatch_p99_MW=float(np.percentile(e, 99)),
             dispatch_max_MW=float(e.max()), dispatch_rmse_MW=float(np.sqrt(sq.mean())),
             cost_gap_mean_pct=float(rel.mean()), cost_abs_err_mean_pct=float(np.abs(rel).mean()),
             r2={f'bus{int(gb[g])+1}': float(r2(Yte[:, g], P[:, g])) for g in act if Ytr[:, g].std() > 1e-9},
             per_gen_MAE_MW={f'bus{int(gb[g])+1}': float(np.abs(P[:, g] - Yte[:, g]).mean() * 100) for g in act if Ytr[:, g].std() > 1e-9})
    # total power balance of dispatch: total generation - true total generation
    r['total_gen_err_MW_mean'] = float(np.abs(P.sum(1) - Yte.sum(1)).mean() * 100)
    res[name] = r
e0 = np.abs(Ytr.mean(0)[None, :] - Yte)[:, act] * 100
res['predict the mean'] = dict(dispatch_mean_MW=float(e0.mean()))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(out_dir(), 'regression_vs_tree_dispatch.json'), 'w'), indent=1)
