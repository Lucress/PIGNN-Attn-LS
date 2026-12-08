"""Build the arrays used by the interpretable baselines from the OPFData release.

Reads pglib_opf_case118_ieee (group 0, no topology perturbation) and stores, for the
train/val/test splits, the per-bus active/reactive load (PD, QD) and the optimal
per-generator active power (PG), plus the static grid data of the first sample
(generator table, per-bus cost coefficients, edge lists).

usage: python models/baselines/extract_opf_arrays.py [--root opfdata/dataset_release_1]
"""
import os, sys, time, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np
from torch_geometric.datasets import OPFDataset

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'shared'))
from opfdata_pipeline import graph_tensors
from common import DEFAULT_ARRAYS

p = argparse.ArgumentParser()
p.add_argument('--root', default=os.path.join(REPO, 'opfdata', 'dataset_release_1'))
p.add_argument('--out', default=DEFAULT_ARRAYS)
p.add_argument('--case', default='pglib_opf_case118_ieee')
a = p.parse_args()

out = {}
for split in ('train', 'val', 'test'):
    ds = OPFDataset(a.root, case_name=a.case, split=split, num_groups=1, topological_perturbations=False)
    n = len(ds); t = time.time()
    nb = int(ds[0]['bus'].x.shape[0]); ng = int(ds[0]['generator'].x.shape[0])
    PD = np.zeros((n, nb), np.float32); QD = np.zeros((n, nb), np.float32); PG = np.zeros((n, ng), np.float32)
    for i in range(n):
        d = ds[i]
        lb = d['load', 'load_link', 'bus'].edge_index[1].numpy()
        x = d['load'].x.numpy()
        np.add.at(PD[i], lb, x[:, 0]); np.add.at(QD[i], lb, x[:, 1])
        PG[i] = d['generator'].y[:, 0].numpy()
        if i == 0 and split == 'train':
            g = graph_tensors(d)
            out['gen_bus'] = d['generator', 'generator_link', 'bus'].edge_index[1].numpy()
            out['gen_x'] = d['generator'].x.numpy()
            out['c1'] = g['Gen_cost_c1'].numpy(); out['c2'] = g['Gen_cost_c2'].numpy()
            out['line_ei'] = d['bus', 'ac_line', 'bus'].edge_index.numpy()
            out['trf_ei'] = d['bus', 'transformer', 'bus'].edge_index.numpy()
    out[f'PD_{split}'] = PD; out[f'QD_{split}'] = QD; out[f'PG_{split}'] = PG
    print(split, n, f'{time.time() - t:.0f}s', flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez_compressed(a.out, **out)
print('wrote', a.out)
