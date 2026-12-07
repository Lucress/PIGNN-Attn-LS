#!/usr/bin/env python3
"""
Head specialization analysis.

For each attention head h ∈ {0,...,H-1}, compute Spearman ρ(attn_h, topology_metric)
across all n_bus buses, using the same topology metrics as analyze_topology_attention.py.

Answers the question: are the H heads redundant (all focus on the same topology)
or specialized (each focuses on a different graph property)?

Usage:
  python analyze_head_specialization.py \
      --ckpts b32_lr1e4:/path/to/ckpt.pt b32_lr3e4:/path2.pt \
      --opfdata_root /path/to/opfdata \
      --case_name pglib_opf_case118_ieee \
      --out_dir results/xai/head_specialization/case118 \
      --n_heads 4 --num_attn_layers 1 \
      --n_scenarios 6
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
for p in [str(_ROOT), str(_ROOT / "shared"), str(_ROOT / "models" / "pignn"),
          str(_ROOT / "models" / "pignn" / "xai")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from opfdata_pipeline import make_opfdata_loaders, graph_tensors, GEN, BUS, build_ybus
from train_valid_test_pignn_opf import branch_rows_from_opfdata
from opf_task import opf_decision_space
from GNSMsg_SelfAttention_armijo_opf import GNSMsg_EdgeSelfAttn_OPF


# ── model loading ──────────────────────────────────────────────────────────────

def _load_model(ckpt_path, n_heads=4, num_attn_layers=1):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    # d_hi = output dim of in_proj; d = output dim of m_head.0 (message dim)
    d_hi = int(sd["in_proj.weight"].shape[0])
    d    = int(sd["m_head.0.weight"].shape[0])
    K    = sum(1 for k in sd if k.startswith("m_head.") and k.endswith(".weight"))
    model = GNSMsg_EdgeSelfAttn_OPF(
        d=d, d_hi=d_hi, K=K, pinn=True, gamma=0.9,
        v_limit=True, use_armijo=True, armijo_mode="geometric_safe",
        n_heads=n_heads, num_attn_layers=num_attn_layers,
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, K


# ── per-head forward ───────────────────────────────────────────────────────────

def forward_per_head(model, batch, device):
    """Return per-head attention: list[K] of (E, H) + edge info."""
    bd = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
          for k, v in batch.items() if k != "hetero"}
    hb = batch["hetero"].to(device)
    br = branch_rows_from_opfdata(hb, device)
    space = opf_decision_space(bd, batch["sizes"], device)
    ctrl = space["Gen_controllable"].to(torch.bool)

    bus_type_raw = bd["bus_type"]
    Y = bd["Ybus"]
    S = bd["S_start"]
    V0 = bd["V_start"].float()
    vmin = space.get("Bus_vmin")
    vmax = space.get("Bus_vmax")

    with torch.no_grad():
        result = model(
            bus_type=bus_type_raw.reshape(1, -1),
            Branch_f_bus=br["Branch_f_bus"].unsqueeze(0),
            Branch_t_bus=br["Branch_t_bus"].unsqueeze(0),
            Branch_status=br["Branch_status"].unsqueeze(0),
            Branch_tau=br["Branch_tau"].unsqueeze(0),
            Branch_shift_deg=br["Branch_shift_deg"].unsqueeze(0),
            Branch_y_series_from=br["Branch_y_series_from"].unsqueeze(0),
            Branch_y_series_to=br["Branch_y_series_to"].unsqueeze(0),
            Branch_y_series_ft=br["Branch_y_series_ft"].unsqueeze(0),
            Branch_y_shunt_from=br["Branch_y_shunt_from"].unsqueeze(0),
            Branch_y_shunt_to=br["Branch_y_shunt_to"].unsqueeze(0),
            Is_trafo=br["Is_trafo"].unsqueeze(0),
            Y=Y, S=S, V0=V0,
            ctrl_mask=ctrl.reshape(1, -1),
            ref_mask=(bus_type_raw.reshape(1, -1) == 3),
            n_nodes_per_graph=batch["sizes"].to(device),
            v_min=(vmin.reshape(1, -1).float() if vmin is not None else None),
            v_max=(vmax.reshape(1, -1).float() if vmax is not None else None),
            return_attn=True,
            return_attn_heads=True,  # (E, H) per step
        )

    # pinn=True → (out, phys_loss, collected_attn, edge_index_dir)
    collected_attn = result[2]  # list[K] of (E, H) tensors
    edge_index_ret = result[3].cpu().numpy()  # (E, 2)

    if not collected_attn:
        return None, None, None

    # Use final iteration (most refined attention)
    attn_final_EH = collected_attn[-1].cpu().numpy()   # (E, H)
    n_bus = int(batch["sizes"].sum().item())
    return attn_final_EH, edge_index_ret, n_bus


# ── edge attention → bus attention per head ────────────────────────────────────

def edge_to_bus_per_head(attn_EH, edge_index, n_bus):
    """
    Scatter directed edge attention to buses: mean of incoming edge attentions.
    Returns (n_bus, H) array.
    """
    E, H = attn_EH.shape
    bus_attn = np.zeros((n_bus, H), dtype=np.float64)
    bus_count = np.zeros(n_bus, dtype=np.int32)
    t_buses = edge_index[:, 1]  # destination bus of each directed edge
    for e in range(E):
        b = int(t_buses[e])
        if 0 <= b < n_bus:
            bus_attn[b] += attn_EH[e]
            bus_count[b] += 1
    nz = bus_count > 0
    bus_attn[nz] /= bus_count[nz, None]
    return bus_attn  # (n_bus, H)


# ── softmax-aware head redundancy ──────────────────────────────────────────────

def ratio_to_uniform(attn_EH, edge_index, n_bus):
    """r = alpha * d_in (1 == uniform attention over the d_in lines entering the bus).
    Returns r (E, H), d_in (n_bus,), dst (E,)."""
    dst = edge_index[:, 1].astype(int)
    d_in = np.bincount(dst, minlength=n_bus).astype(np.float64)
    r = attn_EH.astype(np.float64) * d_in[dst][:, None]
    return r, d_in, dst


def head_pairwise_pearson(r, d_in, dst):
    """Pearson between heads on r, using only edges whose destination has d_in >= 2
    (for d_in == 1 the softmax is trivially 1). Returns (H, H)."""
    keep = d_in[dst] >= 2
    X = r[keep]                       # (E', H)
    return np.corrcoef(X.T)


def source_and_peak_pooling(r, edge_index, n_bus):
    """Pooling that does NOT reduce to 1/d by construction (incoming mean of r is exactly 1):
      src_dev[j]  = mean over OUTGOING edges (j -> i) of (r - 1)   (attention j receives from others, vs uniform)
      peak[j]     = max over INCOMING edges of r                    (how peaked the bus's own attention is)
    Both per head: (n_bus, H)."""
    src = edge_index[:, 0].astype(int); dst = edge_index[:, 1].astype(int)
    H = r.shape[1]
    src_dev = np.zeros((n_bus, H)); cnt = np.zeros(n_bus)
    peak = np.zeros((n_bus, H))
    for e in range(len(src)):
        src_dev[src[e]] += r[e] - 1.0
        cnt[src[e]] += 1
        peak[dst[e]] = np.maximum(peak[dst[e]], r[e])
    nz = cnt > 0
    src_dev[nz] /= cnt[nz, None]
    return src_dev, peak


# ── topology metrics (same as analyze_topology_attention.py) ───────────────────

def build_topology_metrics(first_batch, device):
    import networkx as nx
    hb = first_batch["hetero"]
    data0 = hb[0] if hasattr(hb, "__getitem__") else hb

    edge_types_present = []
    f_buses, t_buses = [], []
    for et in [("bus", "ac_line", "bus"), ("bus", "transformer", "bus")]:
        try:
            ei = data0[et].edge_index.cpu().numpy()
            fb, tb = ei[0].tolist(), ei[1].tolist()
            # OPFData stores each branch once; halve only a genuinely doubled list.
            if len(fb) > 0 and sorted(zip(fb, tb)) == sorted(zip(tb, fb)):
                fb, tb = fb[:len(fb) // 2], tb[:len(tb) // 2]
            f_buses.extend(fb)
            t_buses.extend(tb)
            edge_types_present.append(et)
        except Exception:
            pass

    n_bus = int(data0["bus"].x.shape[0])

    G = nx.Graph()
    G.add_nodes_from(range(n_bus))
    for f, t in zip(f_buses, t_buses):
        G.add_edge(int(f), int(t))

    degree = np.array([G.degree(i) for i in range(n_bus)], dtype=np.float64)
    betweenness = np.array(list(nx.betweenness_centrality(G, normalized=True).values()), dtype=np.float64)
    closeness = np.array(list(nx.closeness_centrality(G).values()), dtype=np.float64)

    # Distance to slack (MATPOWER: bus_type=3)
    bus_x = data0["bus"].x.cpu().numpy()
    slack = int(np.where(bus_x[:, BUS["bus_type"]] == 3)[0][0]) if 3 in bus_x[:, BUS["bus_type"]] else 0
    try:
        lengths = nx.single_source_shortest_path_length(G, slack)
        dist_arr = np.array([lengths.get(i, 999) for i in range(n_bus)], dtype=np.float64)
        max_d = dist_arr[dist_arr < 999].max()
        dist_to_slack = (max_d - dist_arr) / (max_d + 1e-12)   # inverted, like the topology script
    except Exception:
        dist_to_slack = degree * 0.0

    # Electrical influence via PTDF
    try:
        Y_complex = build_ybus(data0).numpy()
        Bbus = -Y_complex.imag.astype(np.float64)
        idx = [i for i in range(n_bus) if i != slack]
        Bbus_red = Bbus[np.ix_(idx, idx)]
        Binv = np.linalg.inv(Bbus_red)
        Bf = np.zeros((len(f_buses), n_bus), dtype=np.float64)
        for l, (fi, ti) in enumerate(zip(f_buses, t_buses)):
            try:
                b_ft = -Y_complex.imag[int(fi), int(ti)]
            except Exception:
                b_ft = 0.0
            Bf[l, int(fi)] += b_ft
            Bf[l, int(ti)] -= b_ft
        PTDF = Bf[:, idx] @ Binv  # (n_br, N-1)
        elec_influence_red = np.abs(PTDF).mean(axis=0)
        elec_influence = np.zeros(n_bus, dtype=np.float64)
        for j, i in enumerate(idx):
            elec_influence[i] = elec_influence_red[j]
    except Exception:
        elec_influence = degree * 0.0

    # Diagonal of Zbus
    try:
        Y_cplx = build_ybus(data0).numpy()
        Zinv = np.linalg.inv(Y_cplx)
        diag_Zbus = 1.0 / (np.abs(np.diag(Zinv)) + 1e-12)
    except Exception:
        diag_Zbus = degree * 0.0

    return {
        "degree": degree, "betweenness": betweenness, "closeness": closeness,
        "dist_to_slack": dist_to_slack, "elec_influence": elec_influence,
        "diag_Zbus": diag_Zbus,
    }


# ── main ───────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True,
                   metavar="NAME:PATH", help="e.g. b32_lr1e4:/path/to/ckpt.pt")
    p.add_argument("--opfdata_root", required=True)
    p.add_argument("--case_name", default="pglib_opf_case118_ieee")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--num_attn_layers", type=int, default=1)
    p.add_argument("--n_scenarios", type=int, default=6,
                   help="number of test scenarios to average over")
    return p.parse_args()


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    args = get_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    ckpt_map = {}
    for item in args.ckpts:
        name, path = item.split(":", 1)
        ckpt_map[name] = path

    # Build topology metrics from first batch
    _, _, _, loader = make_opfdata_loaders(
        args.opfdata_root, args.case_name, batch_size=1,
        max_train=1, max_valid=1, max_test=args.n_scenarios, num_workers=0,
    )
    batches = list(loader)
    if not batches:
        raise RuntimeError("No test batches found")

    print("Building topology metrics...")
    topo = build_topology_metrics(batches[0], device)
    metric_names = list(topo.keys())
    n_bus = len(topo["degree"])
    H = args.n_heads
    print(f"  n_bus={n_bus}, n_heads={H}, topology metrics={metric_names}")

    all_results = {}

    for model_name, ckpt_path in ckpt_map.items():
        print(f"\n=== {model_name} ===")
        try:
            model, K = _load_model(ckpt_path, n_heads=H, num_attn_layers=args.num_attn_layers)
            model = model.to(device)
        except Exception as e:
            print(f"  ÉCHEC chargement: {e}")
            continue

        # Accumulate bus-level attention per head across scenarios
        bus_attn_accum = np.zeros((n_bus, H), dtype=np.float64)
        srcdev_accum = np.zeros((n_bus, H), dtype=np.float64)
        peak_accum = np.zeros((n_bus, H), dtype=np.float64)
        pear_accum = np.zeros((H, H), dtype=np.float64)
        within20, maxr, n_valid = [], [], 0

        for batch in batches:
            try:
                attn_EH, edge_index, nb = forward_per_head(model, batch, device)
                if attn_EH is None:
                    continue
                bus_attn_per_head = edge_to_bus_per_head(attn_EH, edge_index, nb)
                bus_attn_accum += bus_attn_per_head
                r, d_in, dst = ratio_to_uniform(attn_EH, edge_index, nb)
                pear_accum += head_pairwise_pearson(r, d_in, dst)
                sd, pk = source_and_peak_pooling(r, edge_index, nb)
                srcdev_accum += sd; peak_accum += pk
                keep = d_in[dst] >= 2
                within20.append(float((np.abs(r[keep] - 1.0) <= 0.2).mean())); maxr.append(float(r[keep].max()))
                n_valid += 1
            except Exception as e:
                print(f"  Warning forward fail: {e}")
                continue

        if n_valid == 0:
            print(f"  Pas de scénario valide pour {model_name}")
            continue

        bus_attn_mean = bus_attn_accum / n_valid  # (n_bus, H)
        print(f"  Averaged over {n_valid} scenarios")

        # Compute Spearman ρ(attn_h, metric) for each head × metric
        rho_matrix = np.zeros((H, len(metric_names)), dtype=np.float64)
        for h in range(H):
            attn_h = bus_attn_mean[:, h]
            for m_idx, m_name in enumerate(metric_names):
                rho, pval = spearmanr(attn_h, topo[m_name])
                rho_matrix[h, m_idx] = float(rho)
                print(f"  head {h} × {m_name:20s}: ρ={rho:+.3f} (p={pval:.3e})")

        # Also: overall mean (across heads) = what we had before
        attn_mean_all = bus_attn_mean.mean(axis=1)
        rho_mean = np.array([spearmanr(attn_mean_all, topo[m])[0] for m in metric_names])
        print(f"  mean-head × metrics: {dict(zip(metric_names, rho_mean.round(3)))}")

        # softmax-aware redundancy: pairwise Pearson of r = alpha*d_in (1 == uniform)
        pear = pear_accum / n_valid
        off = pear[~np.eye(H, dtype=bool)]
        print(f"  head pairwise Pearson on r (alpha*d_in), mean off-diagonal = {off.mean():.3f} "
              f"(min {off.min():.3f}, max {off.max():.3f})")
        print(f"  share of lines within +-20% of uniform = {np.mean(within20):.3f}; max r = {np.max(maxr):.2f}")
        srcdev_mean = (srcdev_accum / n_valid).mean(axis=1)
        peak_mean = (peak_accum / n_valid).mean(axis=1)
        rho_src = {m: float(spearmanr(srcdev_mean, topo[m])[0]) for m in metric_names}
        rho_peak = {m: float(spearmanr(peak_mean, topo[m])[0]) for m in metric_names}
        print(f"  rho(source deviation-from-uniform, metric): { {k: round(v,3) for k,v in rho_src.items()} }")
        print(f"  rho(incoming peakedness max r, metric)   : { {k: round(v,3) for k,v in rho_peak.items()} }")

        all_results[model_name] = {
            "rho_per_head": rho_matrix.tolist(),
            "rho_mean_head": rho_mean.tolist(),
            "metric_names": metric_names,
            "n_scenarios": n_valid,
            "head_pairwise_pearson_r": pear.tolist(),
            "head_pairwise_pearson_mean_offdiag": float(off.mean()),
            "frac_lines_within_20pct_of_uniform": float(np.mean(within20)),
            "max_r": float(np.max(maxr)),
            "rho_source_deviation": rho_src,
            "rho_incoming_peakedness": rho_peak,
            "true_degree_check": "degree uses ALL 186 branches (fixed from len//2)",
        }

        # ── heatmap per model ─────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(max(6, len(metric_names) * 1.1), max(3, H * 0.8 + 1.5)))
        im = ax.imshow(rho_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(metric_names)))
        ax.set_xticklabels(metric_names, rotation=30, ha="right", fontsize=9)
        ax.set_yticks(range(H))
        ax.set_yticklabels([f"head {h}" for h in range(H)], fontsize=9)
        for h in range(H):
            for m_idx in range(len(metric_names)):
                ax.text(m_idx, h, f"{rho_matrix[h, m_idx]:+.2f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if abs(rho_matrix[h, m_idx]) > 0.6 else "black")
        ax.set_title(f"{model_name} — Spearman ρ(attn_head, topology)", fontsize=11)
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Spearman ρ")
        plt.tight_layout()
        hmap_path = out_dir / f"{model_name}_head_specialization_heatmap.png"
        fig.savefig(hmap_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {hmap_path}")

        # ── radar / bar plot: head diversity ─────────────────────────────────
        fig2, axes = plt.subplots(1, H, figsize=(H * 2.5, 3.5), sharey=True)
        if H == 1:
            axes = [axes]
        cmap = plt.colormaps["tab10"]
        for h, ax2 in enumerate(axes):
            vals = rho_matrix[h]
            colors = [cmap(0) if v > 0 else cmap(3) for v in vals]
            ax2.barh(metric_names, vals, color=colors)
            ax2.axvline(0, color="k", linewidth=0.8)
            ax2.set_xlim(-1, 1)
            ax2.set_title(f"head {h}", fontsize=9)
            ax2.tick_params(labelsize=8)
        fig2.suptitle(f"{model_name} — per-head topology alignment", fontsize=10)
        plt.tight_layout()
        bar_path = out_dir / f"{model_name}_head_bars.png"
        fig2.savefig(bar_path, dpi=120, bbox_inches="tight")
        plt.close(fig2)
        print(f"  → {bar_path}")

    # ── cross-model summary heatmap ───────────────────────────────────────────
    if len(all_results) > 1:
        fig3, axes3 = plt.subplots(1, len(all_results),
                                   figsize=(len(metric_names) * 1.0 * len(all_results), H * 0.9 + 2),
                                   sharey=True)
        if not isinstance(axes3, (list, np.ndarray)):
            axes3 = [axes3]
        for ax3, (mn, res) in zip(axes3, all_results.items()):
            rho = np.array(res["rho_per_head"])
            im3 = ax3.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax3.set_xticks(range(len(metric_names)))
            ax3.set_xticklabels(metric_names, rotation=30, ha="right", fontsize=8)
            ax3.set_yticks(range(H))
            ax3.set_yticklabels([f"h{h}" for h in range(H)], fontsize=8)
            ax3.set_title(mn, fontsize=9)
            for h in range(H):
                for mi in range(len(metric_names)):
                    ax3.text(mi, h, f"{rho[h,mi]:+.2f}",
                             ha="center", va="center", fontsize=7,
                             color="white" if abs(rho[h,mi]) > 0.6 else "black")
        plt.colorbar(im3, ax=axes3[-1], fraction=0.03, pad=0.02, label="ρ")
        plt.suptitle("Cross-model head specialization — Spearman ρ(attn_head, topology)", fontsize=10)
        plt.tight_layout()
        cm_path = out_dir / "cross_model_head_specialization.png"
        fig3.savefig(cm_path, dpi=120, bbox_inches="tight")
        plt.close(fig3)
        print(f"\n→ Cross-model: {cm_path}")

    # Save JSON summary
    summary_path = out_dir / "head_specialization_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n=== Summary saved → {summary_path} ===")

    # Print interpretation
    print("\n=== Interprétation ===")
    for mn, res in all_results.items():
        rho = np.array(res["rho_per_head"])
        print(f"\n{mn}:")
        for h in range(H):
            best_metric = metric_names[np.argmax(np.abs(rho[h]))]
            best_rho = rho[h, np.argmax(np.abs(rho[h]))]
            print(f"  head {h}: dominant = {best_metric} (ρ={best_rho:+.3f})")
        # Diversity: std of dominant metrics across heads
        dominants = [np.argmax(np.abs(rho[h])) for h in range(H)]
        n_distinct = len(set(dominants))
        print(f"  Diversité: {n_distinct}/{H} métriques dominantes distinctes "
              f"({'spécialisé' if n_distinct > 1 else 'REDONDANT'})")


if __name__ == "__main__":
    main()
