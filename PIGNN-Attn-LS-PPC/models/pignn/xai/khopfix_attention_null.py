#!/usr/bin/env python3
"""
Attention vs. uniform-attention null on the SAME (possibly k-hop expanded) graph, for the controlled
k-hop study (b4_pdl recipe, one factor changed).

For every checkpoint  name:path@k  (k = attn_k_hop used at training time; it cannot be inferred from the
state dict) it runs N test scenarios and writes <out_dir>/<name>/khopfix_attention_null.json with:
  - uniformity statistics of the real attention (r = alpha * d_in, 1 = uniform)
  - Spearman rho(saliency, degree / betweenness / closeness) for the REAL attention and for the NULL
    (alpha = 1/d_in on the same expanded graph), with the two saliency poolings used in the paper code:
        'lines'    : mean over incident physical lines of the undirected line attention (analyze_topology_attention)
        'incoming' : mean over incoming directed edges (analyze_gridfm_xai)  -> exactly 1/d_in for the null
  - scenario-to-scenario stability of the attention (mean pairwise Pearson of r)
Correct edge handling: the first 2*n_branches directed edges are the physical lines
([f->t block][t->f block]); synthetic k-hop pairs are appended after them (fixed _expand_to_k_hop).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import networkx as nx
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
for _p in [str(_ROOT), str(_ROOT / "shared"), str(_ROOT / "models" / "pignn"), str(_HERE)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_attention_lmp import _load_model, get_attention_and_loading   # noqa: E402
from opfdata_pipeline import make_opfdata_loaders                          # noqa: E402


def _rho(a, b):
    r = spearmanr(a, b)[0]
    return float(r) if np.isfinite(r) else float("nan")


def pool_lines(alpha_line, f, t, n):
    s = np.zeros(n); c = np.zeros(n)
    np.add.at(s, f, alpha_line); np.add.at(s, t, alpha_line)
    np.add.at(c, f, 1); np.add.at(c, t, 1)
    return s / np.maximum(c, 1)


def pool_incoming(alpha_dir, dst, n):
    s = np.zeros(n); c = np.zeros(n)
    np.add.at(s, dst, alpha_dir); np.add.at(c, dst, 1)
    return s / np.maximum(c, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name:path@k")
    ap.add_argument("--opfdata_root", required=True)
    ap.add_argument("--case_name", default="pglib_opf_case118_ieee")
    ap.add_argument("--n_scenarios", type=int, default=100)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--num_attn_layers", type=int, default=1)
    args = ap.parse_args()

    _, _, _, loader = make_opfdata_loaders(args.opfdata_root, args.case_name, batch_size=1,
                                           max_train=1, max_valid=1, max_test=args.n_scenarios, num_workers=0)
    batches = []
    for i, b in enumerate(loader):
        if i >= args.n_scenarios:
            break
        batches.append(b)
    print(f"[null] {len(batches)} scenarios", flush=True)
    dev = torch.device("cpu")

    for item in args.ckpts:
        name, rest = item.split(":", 1)
        path, k = (rest.rsplit("@", 1) + ["1"])[:2] if "@" in rest else (rest, "1")
        k = int(k)
        model, _ = _load_model(path, n_heads=args.n_heads, num_attn_layers=args.num_attn_layers, attn_k_hop=k)
        model.eval()

        sal = {m: {"real": [], "null": []} for m in ("lines", "incoming")}
        met = None
        r_all, frac20, medr, normH, maxr = [], [], [], [], []
        rho_step = {"incoming_stepmean": [], "lines_stepmean": [], "per_step_incoming": []}
        rho = {m: {s: {"degree": [], "betweenness": [], "closeness": []} for s in ("real", "null")} for m in ("lines", "incoming")}
        for i, b in enumerate(batches):
            rec = get_attention_and_loading(model, b, dev)
            nb, n = rec["n_branches"], rec["n_nodes"]
            ei = np.asarray(rec["edge_index_dir"]); a = np.asarray(rec["attn_dir_final"], dtype=np.float64)
            src, dst = ei[:, 0], ei[:, 1]
            f, t = rec["f_buses"], rec["t_buses"]
            if met is None:  # topology metrics of the PHYSICAL graph (parallel lines merged), as in the paper code
                G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(zip(f.tolist(), t.tolist()))
                bc, cc = nx.betweenness_centrality(G), nx.closeness_centrality(G)
                met = {"degree": np.array([G.degree[j] for j in range(n)], float),
                       "betweenness": np.array([bc[j] for j in range(n)]),
                       "closeness": np.array([cc[j] for j in range(n)])}
            d_in = np.bincount(dst, minlength=n).astype(float)
            null = 1.0 / d_in[dst]
            r = a * d_in[dst]                                   # 1 == uniform
            mask = d_in[dst] >= 2
            r_all.append(r)
            frac20.append(float(np.mean(np.abs(r[mask] - 1) <= 0.2))); medr.append(float(np.median(r[mask]))); maxr.append(float(r.max()))
            # normalised entropy per destination bus (d>=2), averaged
            H = []
            for j in range(n):
                idx = np.where(dst == j)[0]
                if len(idx) >= 2:
                    p = a[idx] / a[idx].sum(); H.append(float(-(p * np.log(p + 1e-12)).sum() / np.log(len(idx))))
            normH.append(float(np.mean(H)))
            # physical-line attention (undirected mean of f->t and t->f), real and null
            al_real = (a[:nb] + a[nb:2 * nb]) / 2.0
            al_null = (null[:nb] + null[nb:2 * nb]) / 2.0
            pools = {"lines": (pool_lines(al_real, f, t, n), pool_lines(al_null, f, t, n)),
                     "incoming": (pool_incoming(a, dst, n), pool_incoming(null, dst, n))}
            for m, (sr, sn) in pools.items():
                for mn, mv in met.items():
                    rho[m]["real"][mn].append(_rho(sr, mv)); rho[m]["null"][mn].append(_rho(sn, mv))
            # step-averaged attention: average each directed edge over ALL Newton steps first, then pool per bus
            # (incoming = mean over the lines arriving at the bus), and rho(degree) at every single step
            per = np.asarray(rec["attn_dir_per_iter"], dtype=np.float64)        # (K, E_dir)
            a_mean = per.mean(0)
            rho_step["incoming_stepmean"].append(_rho(pool_incoming(a_mean, dst, n), met["degree"]))
            rho_step["lines_stepmean"].append(_rho(pool_lines((a_mean[:nb] + a_mean[nb:2 * nb]) / 2.0, f, t, n), met["degree"]))
            rho_step["per_step_incoming"].append([_rho(pool_incoming(per[s], dst, n), met["degree"]) for s in range(per.shape[0])])
            if (i + 1) % 20 == 0:
                print(f"  {name}: {i + 1}/{len(batches)}", flush=True)

        R = np.array(r_all)
        corr = [float(np.corrcoef(R[0], R[j])[0, 1]) for j in range(1, len(R))] if len(R) > 1 else []
        out = {
            "name": name, "attn_k_hop": k, "n_scenarios": len(batches), "n_directed_edges": int(len(R[0])),
            "uniformity": {"frac_within_20pct": float(np.mean(frac20)), "median_r": float(np.mean(medr)),
                           "max_r": float(np.max(maxr)), "normalised_entropy": float(np.mean(normH))},
            "scenario_stability_corr_r": float(np.mean(corr)) if corr else None,
            "rho": {m: {s: {mn: {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))} for mn, v in d.items()} for s, d in dd.items()}
                    for m, dd in rho.items()},
        }
        out["rho_degree_step_averaged"] = {"incoming_mean_over_steps": float(np.nanmean(rho_step["incoming_stepmean"])),
                                           "lines_mean_over_steps": float(np.nanmean(rho_step["lines_stepmean"])),
                                           "per_step_incoming": np.nanmean(np.array(rho_step["per_step_incoming"]), 0).tolist()}
        print("  step-averaged rho(degree) incoming:", round(out["rho_degree_step_averaged"]["incoming_mean_over_steps"], 3),
              " lines:", round(out["rho_degree_step_averaged"]["lines_mean_over_steps"], 3))
        od = Path(args.out_dir) / name; od.mkdir(parents=True, exist_ok=True)
        (od / "khopfix_attention_null.json").write_text(json.dumps(out, indent=1))
        print(f"\n=== {name} (k={k}, E_dir={out['n_directed_edges']}) ===")
        print(f"  uniformity: {out['uniformity']}   scenario-stability corr(r): {out['scenario_stability_corr_r']}")
        for m in ("lines", "incoming"):
            for mn in ("degree", "betweenness", "closeness"):
                rr, nn = out["rho"][m]["real"][mn]["mean"], out["rho"][m]["null"][mn]["mean"]
                print(f"  rho[{m:8s}] {mn:12s} real {rr:+.3f}  null {nn:+.3f}  (real-null {rr - nn:+.3f})")
    print("done")


if __name__ == "__main__":
    main()
