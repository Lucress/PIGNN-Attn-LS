"""Decision TREE (classifier) on generator STATE: loads (118 buses) -> {at Pmin(=0), between, at Pmax} per generator.
Trained on the 13,500 optimal OPF solutions, tested on the 750 test scenarios. Groups come from the tree itself:
a generator whose tree is ONE pure leaf is 'always max' / 'always zero'; a tree that splits is 'adjustable'."""
import os, json, numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from common import load_arrays, out_dir
HERE = out_dir()
D = T = load_arrays()
Xtr, Xte = D['PD_train'].astype(float), D['PD_test'].astype(float); Ytr, Yte = D['PG_train'].astype(float), D['PG_test'].astype(float)
gb = D['gen_bus']; gx = T['gen_x']; tol = 1e-3
names = ['at zero', 'between', 'at Pmax']
def state(P, g):
    pmin, pmax = gx[g, 2], gx[g, 3]
    return np.where(P[:, g] >= pmax - tol, 2, np.where(P[:, g] <= pmin + tol, 0, 1))
res = {}; groups = {'always at Pmax': [], 'always at zero': [], 'adjustable': []}
for g in range(len(gb)):
    if gx[g, 3] <= 0: continue
    ytr, yte = state(Ytr, g), state(Yte, g)
    t = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
    acc = float((t.predict(Xte) == yte).mean()); leaves = int(t.get_n_leaves()); b = int(gb[g]) + 1
    cls = t.classes_.tolist()
    if leaves == 1: grp = 'always at Pmax' if cls == [2] else 'always at zero' if cls == [0] else 'adjustable'
    else: grp = 'adjustable'
    groups[grp].append(b)
    res[b] = dict(group=grp, leaves=leaves, test_accuracy=acc, share_train={names[c]: float((ytr == c).mean()) for c in np.unique(ytr)},
                  root_split=(f'load at bus {int(t.tree_.feature[0]) + 1} <= {t.tree_.threshold[0]:.3f} pu' if leaves > 1 else None))
print(json.dumps(groups)); 
for b, r in sorted(res.items()): print(b, r['group'], 'leaves', r['leaves'], 'acc %.4f' % r['test_accuracy'], r['share_train'], r['root_split'])
json.dump(dict(groups=groups, per_generator=res), open(os.path.join(HERE, 'results_tree_states.json'), 'w'), indent=1)
