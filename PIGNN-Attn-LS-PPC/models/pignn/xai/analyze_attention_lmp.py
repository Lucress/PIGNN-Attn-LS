"""
Attention ↔ Congestion / LMP analysis for PIGNN-Attn-LS AC-OPF.

Contribution 3: Shows that PIGNN edge attention weights correlate with line
loading (|P_line| / Rate_A) and generator marginal costs (proxy LMP), i.e.
the model implicitly learns which lines matter economically.

Outputs in <out_dir>/:
    attention_vs_loading_scatter.png   scatter attention vs line loading
    attention_by_bus_type.png          boxplot attention by node type
    attention_newton_animation_sc{N}.gif  animated attention over K Newton iters
    case_study_{N}.png                 3-panel narrative (if --case_study_scenario)
    attention_lmp_results.json         Spearman/Pearson per scenario + global

Usage (run from PIGNN-Attn-LS-PPC/):
    python analyze_attention_lmp.py \\
        --ckpt results/ckpt/pignn_opf_pinn_opfdata_5k_best.pt \\
        --opfdata_root opfdata/dataset_release_1 \\
        --case_name pglib_opf_case118_ieee \\
        --n_scenarios 20 \\
        --out_dir results/xai_attention \\
        --K 30 --n_heads 4 --num_attn_layers 1 \\
        [--case_study_scenario 3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # éviter crash OpenMP sur Windows

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

# ── palette & style ───────────────────────────────────────────────────────────

BLUE   = "#2E6BAD"
ORANGE = "#E07B39"
RED    = "#C0392B"
GREEN  = "#3A9E6A"
GRAY   = "#A0A0A0"
GOLD   = "#F0C040"

RCPARAMS = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
}


# ── model loading ─────────────────────────────────────────────────────────────

def _load_model(ckpt_path, n_heads=4, num_attn_layers=1, attn_k_hop=1):
    """attn_k_hop cannot be inferred from the state dict (k-hop adds no parameter): pass it explicitly."""
    from GNSMsg_SelfAttention_armijo_opf import GNSMsg_EdgeSelfAttn_OPF
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    d_hi = state["in_proj.weight"].shape[0]
    d    = state["m_head.0.weight"].shape[0]
    K    = sum(1 for k in state if k.startswith("m_head.") and k.endswith(".weight"))
    # in_proj takes [bus_feat, m]: default in_dim = 4 bus_feat + d message
    # cost_features adds c1/c2 → in_dim = 6 + d (2 extra features)
    in_dim = state["in_proj.weight"].shape[1]
    use_cost_features = (in_dim == d + 6)
    model = GNSMsg_EdgeSelfAttn_OPF(
        d=d, d_hi=d_hi, K=K, n_heads=n_heads,
        num_attn_layers=num_attn_layers,
        pinn=True, use_armijo=True, armijo_mode="geometric_safe",
        use_global_attn=False,
        use_cost_features=use_cost_features,
        attn_k_hop=int(attn_k_hop),
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[attn] PIGNN loaded: d={d}, d_hi={d_hi}, K={K}, use_cost_features={use_cost_features}, attn_k_hop={int(attn_k_hop)}")
    return model, K


# ── forward with attention ────────────────────────────────────────────────────

def get_attention_and_loading(model, batch, device):
    """
    Run PIGNN forward with return_attn=True; compute line loading from V_pred.

    Returns dict:
        attn_final    [n_branches]  attention averaged over directions, final iter
        attn_per_iter list[K] of [n_branches] arrays
        loading       [n_branches]  |P_line_pred| / Rate_A
        P_line        [n_branches]  signed active power flow (pu)
        f_buses       [n_branches]  int
        t_buses       [n_branches]  int
        V_pred        [N, 2]
        bus_type      [N]  int (1=PQ, 2=PV, 3=ref)
        cost_c1       [N]  float, 0 for non-gen buses
        n_nodes       int
    """
    from opf_task import opf_decision_space
    from train_valid_test_pignn_opf import branch_rows_from_opfdata

    bd  = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
           for k, v in batch.items() if k != "hetero"}
    hb  = batch["hetero"].to(device)
    br  = branch_rows_from_opfdata(hb, device)
    space = opf_decision_space(bd, batch["sizes"], device)
    ctrl  = space["Gen_controllable"].to(torch.bool)
    Y     = bd["Ybus"]
    S     = bd["S_start"]
    V0    = bd["V_start"].float()
    bus_type_raw = bd["bus_type"]

    n_nodes   = int(batch["sizes"].sum().item())
    f_buses   = br["Branch_f_bus"].squeeze(0).cpu().numpy().astype(int)
    t_buses   = br["Branch_t_bus"].squeeze(0).cpu().numpy().astype(int)
    n_branches = len(f_buses)
    # Rate_A: col 6 of ac_line edge_attr, col 4 of transformer edge_attr
    # (see AC_LINE / TRAFO column layouts in opfdata_pipeline.py)
    ac_ea = hb[("bus", "ac_line", "bus")].edge_attr          # [n_ac, 9]
    tr_ea = hb[("bus", "transformer", "bus")].edge_attr      # [n_tr, >=5]
    n_ac = ac_ea.shape[0]; n_tr = tr_ea.shape[0]
    rate_a_ac = ac_ea[:, 6].cpu().numpy().astype(np.float32) if n_ac > 0 else np.array([], dtype=np.float32)
    rate_a_tr = tr_ea[:, 4].cpu().numpy().astype(np.float32) if n_tr > 0 else np.array([], dtype=np.float32)
    rate_a_np = np.concatenate([rate_a_ac, rate_a_tr])      # same order as br
    rate_a_np = np.where(rate_a_np < 1e-6, 1.0, rate_a_np)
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
            return_attn_heads=False,
        )

    # pinn=True → (out, phys_loss, collected_attn, edge_index_dir)
    # pinn=False → (out, None, collected_attn, edge_index_dir)
    V_pred_t = result[0]
    if isinstance(result[1], list):
        # Non-pinn path: (out, collected_attn, edge_index_dir)
        collected_attn = result[1]
        edge_index_ret = result[2].numpy() if len(result) > 2 else None
    else:
        # Pinn path: result[1] = phys_loss (scalar tensor)
        collected_attn = result[2] if len(result) > 2 else []
        edge_index_ret = result[3].numpy() if len(result) > 3 else None
    V_pred = V_pred_t.squeeze(0).cpu().numpy().astype(np.float32)   # [N, 2]

    # Directed → undirected attention using returned edge_index if available
    # Directed edge order (see _build_directed_edges_single): [f->t for every branch] then
    # [t->f for every branch]; with k-hop attention the synthetic multi-hop pairs are APPENDED
    # after these 2*n_branches original edges (fixed _expand_to_k_hop), so the first
    # 2*n_branches entries always belong to the physical lines.
    attn_per_iter = []
    attn_dir_per_iter = []
    for alpha_dir in collected_attn:
        a = alpha_dir.cpu().numpy().astype(np.float32) if hasattr(alpha_dir, 'cpu') else np.asarray(alpha_dir, dtype=np.float32)
        n_dir = len(a)
        if n_dir >= 2 * n_branches:
            alpha_und = (a[:n_branches] + a[n_branches:2 * n_branches]) / 2.0
        else:
            raise RuntimeError(f"attention has {n_dir} directed edges, expected >= {2 * n_branches}")
        attn_per_iter.append(alpha_und)
        attn_dir_per_iter.append(a)

    attn_final = attn_per_iter[-1] if attn_per_iter else np.zeros(n_branches)
    attn_dir_final = attn_dir_per_iter[-1] if attn_dir_per_iter else None

    # Line flows from V_pred
    P_line, loading = compute_line_flows(V_pred, br, rate_a_np, n_branches)

    # Bus-level cost c1 (0 for non-gen)
    cost_c1_bus = np.zeros(n_nodes, dtype=np.float32)
    if "Gen_cost_c1" in space:
        ctrl_np = ctrl.reshape(-1).cpu().numpy()
        c1_np   = space["Gen_cost_c1"].reshape(-1).cpu().numpy()
        for bus_idx in range(n_nodes):
            if ctrl_np[bus_idx]:
                cost_c1_bus[bus_idx] = float(c1_np[bus_idx])

    return {
        "attn_final":    attn_final,
        "attn_per_iter": attn_per_iter,
        "attn_dir_final": attn_dir_final,      # (E_dir,) final-iteration attention of ALL directed edges (head mean)
        "attn_dir_per_iter": attn_dir_per_iter,  # list[K] of (E_dir,) : every Newton step (for step-averaged / per-step analysis)
        "edge_index_dir": edge_index_ret,      # (E_dir, 2) matching edge list (original edges first, then k-hop pairs)
        "loading":       loading,
        "P_line":        P_line,
        "f_buses":       f_buses,
        "t_buses":       t_buses,
        "V_pred":        V_pred,
        "bus_type":      bus_type_raw.reshape(-1).cpu().numpy().astype(int),
        "cost_c1":       cost_c1_bus,
        "n_nodes":       n_nodes,
        "n_branches":    n_branches,
    }


def compute_line_flows(V_pred, br, rate_a_np, n_branches):
    """
    AC line active power flow from predicted voltages.
    rate_a_np: np.float32 array [n_branches] of thermal ratings in pu.
    Returns (P_line [n_branches], loading [n_branches]).
    """
    v_mag   = V_pred[:, 0].astype(np.complex128)
    v_ang   = V_pred[:, 1].astype(np.complex128)
    V_c     = v_mag * np.exp(1j * v_ang)   # complex voltage [N]

    f_buses = br["Branch_f_bus"].squeeze(0).cpu().numpy().astype(int)
    t_buses = br["Branch_t_bus"].squeeze(0).cpu().numpy().astype(int)
    y_ft    = br["Branch_y_series_ft"].squeeze(0).cpu().numpy().astype(np.complex128)
    y_sf    = br["Branch_y_shunt_from"].squeeze(0).cpu().numpy().astype(np.complex128)

    P_line = np.zeros(n_branches, dtype=np.float32)
    for l in range(n_branches):
        f, t = f_buses[l], t_buses[l]
        I_ft = y_ft[l] * (V_c[f] - V_c[t]) + y_sf[l] * V_c[f]
        S_ft = V_c[f] * np.conj(I_ft)
        P_line[l] = float(np.real(S_ft))

    if rate_a_np is not None and len(rate_a_np) == n_branches:
        loading = np.abs(P_line) / rate_a_np
    else:
        p_max = np.abs(P_line).max()
        loading = np.abs(P_line) / (p_max + 1e-12)

    return P_line, loading


# ── network layout (cached) ───────────────────────────────────────────────────

def build_network_layout(f_buses, t_buses, n_nodes, layout="kamada_kawai"):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for f, t in zip(f_buses, t_buses):
        G.add_edge(int(f), int(t))
    if layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(G)
    elif layout == "spring":
        pos = nx.spring_layout(G, seed=42)
    else:
        pos = nx.circular_layout(G)
    return G, pos


# ── animated GIF: attention over Newton iterations ────────────────────────────

def animate_newton_attention(attn_per_iter, f_buses, t_buses, n_nodes, V_pred,
                             pos, out_path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize
    from matplotlib.animation import FuncAnimation
    import networkx as nx

    plt.rcParams.update(RCPARAMS)

    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    edges = [(int(f_buses[l]), int(t_buses[l])) for l in range(len(f_buses))]
    for e in edges:
        G.add_edge(*e)

    K = len(attn_per_iter)
    # Voltage deviation for node colours
    v_dev = np.abs(V_pred[:, 0] - 1.0)
    v_dev_norm = v_dev / (v_dev.max() + 1e-12)

    cmap_node = cm.RdYlGn_r
    cmap_edge = cm.YlOrRd
    norm_e = Normalize(vmin=0, vmax=1)
    node_colors_base = [cmap_node(v_dev_norm[j]) for j in range(n_nodes)]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis("off")

    def _draw(k):
        ax.cla()
        ax.axis("off")
        alpha_k = attn_per_iter[k]
        alpha_norm = alpha_k / (alpha_k.max() + 1e-12)
        edge_colors = [cmap_edge(norm_e(alpha_norm[l])) for l in range(len(edges))]
        edge_widths = [0.5 + 3.0 * alpha_norm[l] for l in range(len(edges))]

        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=edges,
                               edge_color=edge_colors, width=edge_widths, alpha=0.85)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors_base,
                               node_size=40, alpha=0.9)

        t_str = title or ""
        ax.set_title(f"PIGNN attention — Newton iteration {k+1}/{K}\n{t_str}",
                     fontsize=10, fontweight="bold")

        # Colourbar approximation via text
        ax.text(0.98, 0.02, "edge ← low attention | high →",
                transform=ax.transAxes, fontsize=7,
                ha="right", va="bottom", color="#555")

    anim = FuncAnimation(fig, _draw, frames=K, interval=150, repeat=True)
    anim.save(out_path, writer="pillow", fps=6)
    plt.close()
    print(f"[attn] Saved animation: {out_path}")


# ── scatter: attention vs loading ─────────────────────────────────────────────

def plot_attention_vs_congestion(attn_all, loading_all, out_dir):
    from scipy.stats import spearmanr, pearsonr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RCPARAMS)

    attn    = np.concatenate(attn_all)
    loading = np.concatenate(loading_all)
    mask    = np.isfinite(attn) & np.isfinite(loading)
    attn, loading = attn[mask], loading[mask]

    rho, p_sp = spearmanr(attn, loading)
    r,   p_pe = pearsonr(attn, loading)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(loading, attn, alpha=0.25, s=8, color=BLUE, rasterized=True)

    # Trend line
    z = np.polyfit(loading, attn, 1)
    xr = np.linspace(loading.min(), loading.max(), 200)
    ax.plot(xr, np.polyval(z, xr), color=ORANGE, linewidth=1.5,
            label=f"Spearman ρ={rho:.3f}  Pearson r={r:.3f}")

    ax.set_xlabel("Line loading  |P| / Rate_A  (p.u.)", fontsize=11)
    ax.set_ylabel("Edge attention weight α", fontsize=11)
    ax.set_title("PIGNN attention vs. line congestion", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)

    path = os.path.join(out_dir, "attention_vs_loading_scatter.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[attn] Saved: {path}")
    return float(rho), float(r)


# ── boxplot: attention by bus type ────────────────────────────────────────────

def plot_attention_by_bus_type(records, out_dir):
    """
    records: list of dicts {attn_final, f_buses, t_buses, bus_type, n_nodes}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RCPARAMS)

    # For each edge, classify by the max bus_type of its endpoints
    # bus_type: 1=PQ load, 2=PV gen, 3=ref/slack
    TYPE_LABEL = {1: "Load (PQ)", 2: "Generator (PV)", 3: "Slack (ref)"}
    buckets = {1: [], 2: [], 3: []}

    for rec in records:
        a    = rec["attn_final"]
        fb   = rec["f_buses"]
        tb   = rec["t_buses"]
        btyp = rec["bus_type"]
        for l in range(len(a)):
            t_f = int(btyp[fb[l]])
            t_t = int(btyp[tb[l]])
            # Classify edge by the highest-type endpoint (slack > gen > load)
            edge_type = max(t_f, t_t)
            if edge_type in buckets:
                buckets[edge_type].append(float(a[l]))

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    data   = [buckets[k] for k in [1, 2, 3] if buckets[k]]
    labels = [TYPE_LABEL[k] for k in [1, 2, 3] if buckets[k]]
    colors = [BLUE, GREEN, RED][:len(data)]

    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color="black", linewidth=1.5),
                    whiskerprops=dict(linewidth=1.0),
                    capprops=dict(linewidth=1.0),
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Edge attention weight α", fontsize=11)
    ax.set_title("Attention by incident bus type", fontsize=12, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)

    path = os.path.join(out_dir, "attention_by_bus_type.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[attn] Saved: {path}")


# ── case study: 3-panel figure ────────────────────────────────────────────────

def plot_case_study(rec, pos, G, scenario_idx, out_dir):
    """
    3-panel figure:
      left   – network map: node colour = |V-1|, edge width/colour = attention
      centre – top-10 edges by attention + their loading
      right  – per-bus cost c1 (proxy LMP) with attention overlay
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize
    import networkx as nx

    plt.rcParams.update(RCPARAMS)

    attn    = rec["attn_final"]
    loading = rec["loading"]
    V_pred  = rec["V_pred"]
    fb      = rec["f_buses"]
    tb      = rec["t_buses"]
    btyp    = rec["bus_type"]
    cost_c1 = rec["cost_c1"]
    n_br    = rec["n_branches"]
    n_no    = rec["n_nodes"]

    fig = plt.figure(figsize=(16, 5.5))
    gs  = fig.add_gridspec(1, 3, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # ── Panel 1: network map ──────────────────────────────────────────────────
    v_dev      = np.abs(V_pred[:, 0] - 1.0)
    v_dev_norm = v_dev / (v_dev.max() + 1e-12)
    attn_norm  = attn / (attn.max() + 1e-12)
    cmap_n = cm.RdYlGn_r
    cmap_e = cm.YlOrRd
    edges  = [(int(fb[l]), int(tb[l])) for l in range(n_br)]
    ec     = [cmap_e(attn_norm[l]) for l in range(n_br)]
    ew     = [0.4 + 3.0 * attn_norm[l] for l in range(n_br)]
    nc     = [cmap_n(v_dev_norm[j]) for j in range(n_no)]

    nx.draw_networkx_edges(G, pos, ax=ax1, edgelist=edges,
                           edge_color=ec, width=ew, alpha=0.85)
    nx.draw_networkx_nodes(G, pos, ax=ax1, node_color=nc,
                           node_size=35, alpha=0.9, cmap=cmap_n)
    # Highlight most congested line
    top_line = int(np.argmax(loading))
    ax1.annotate("", xy=pos[tb[top_line]], xytext=pos[fb[top_line]],
                 arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.0))
    ax1.set_title(f"Network — scenario {scenario_idx+1}\n"
                  "node: |V−1|, edge: attention", fontsize=10, fontweight="bold")
    ax1.axis("off")

    # ── Panel 2: top-10 lines by attention ───────────────────────────────────
    top10 = np.argsort(attn)[::-1][:10]
    labels2 = [f"{fb[l]}→{tb[l]}" for l in top10]
    ax2.barh(range(10), attn[top10], color=BLUE, alpha=0.8, label="Attention")
    ax2b = ax2.twiny()
    ax2b.barh(range(10), loading[top10], color=ORANGE, alpha=0.5, label="Loading")
    ax2b.set_xlabel("Line loading (p.u.)", fontsize=9, color=ORANGE)
    ax2b.tick_params(axis="x", colors=ORANGE)

    ax2.set_yticks(range(10))
    ax2.set_yticklabels(labels2, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Attention weight α", fontsize=9, color=BLUE)
    ax2.tick_params(axis="x", colors=BLUE)
    ax2.set_title("Top-10 edges by attention\nvs. line loading", fontsize=10,
                  fontweight="bold")
    lines1, lbls1 = ax2.get_legend_handles_labels()
    lines2, lbls2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbls1 + lbls2, fontsize=8, loc="lower right")

    # ── Panel 3: LMP proxy (cost_c1) + neighbour attention ───────────────────
    gen_buses  = np.where(cost_c1 > 0)[0]
    if len(gen_buses) == 0:
        ax3.text(0.5, 0.5, "No generator cost data", ha="center", va="center",
                 transform=ax3.transAxes)
        ax3.set_title("Generator cost (proxy LMP)", fontsize=10, fontweight="bold")
    else:
        c1_sorted = gen_buses[np.argsort(cost_c1[gen_buses])[::-1]][:15]
        c1_vals   = cost_c1[c1_sorted]
        # Average attention of edges incident to each gen bus
        inc_attn  = np.array([
            np.mean(attn[np.where((fb == b) | (tb == b))[0]] + 1e-12)
            for b in c1_sorted
        ])
        x = np.arange(len(c1_sorted))
        bar_w = 0.4
        ax3.bar(x - bar_w/2, c1_vals / (c1_vals.max() + 1e-12),
                bar_w, color=RED, alpha=0.75, label="Cost c₁ (norm.)")
        ax3.bar(x + bar_w/2, inc_attn / (inc_attn.max() + 1e-12),
                bar_w, color=BLUE, alpha=0.75, label="Incident attn (norm.)")
        ax3.set_xticks(x)
        ax3.set_xticklabels([str(b) for b in c1_sorted], rotation=45,
                            ha="right", fontsize=8)
        ax3.set_ylabel("Normalised value", fontsize=9)
        ax3.set_title("Generator cost vs. incident attention\n(proxy LMP)", fontsize=10,
                      fontweight="bold")
        ax3.legend(fontsize=8)
        ax3.yaxis.grid(True, linestyle="--", alpha=0.4)

    path = os.path.join(out_dir, f"case_study_{scenario_idx+1}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[attn] Saved case study: {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Attention ↔ congestion/LMP analysis")
    p.add_argument("--ckpt",                 required=True)
    p.add_argument("--opfdata_root",         required=True)
    p.add_argument("--case_name",            default="pglib_opf_case118_ieee")
    p.add_argument("--n_scenarios",          type=int, default=20)
    p.add_argument("--out_dir",              default="results/xai_attention")
    p.add_argument("--K",                    type=int, default=30)
    p.add_argument("--n_heads",              type=int, default=4)
    p.add_argument("--num_attn_layers",      type=int, default=1)
    p.add_argument("--network_layout",       choices=["kamada_kawai", "spring", "circular"],
                   default="kamada_kawai")
    p.add_argument("--case_study_scenario",  type=int, default=None,
                   help="1-indexed scenario for the 3-panel case study figure")
    p.add_argument("--n_animate",            type=int, default=3,
                   help="Number of GIF animations to produce (first N scenarios)")
    p.add_argument("--d",                    type=int, default=4)
    p.add_argument("--d_hi",                 type=int, default=32)
    p.add_argument("--attn_k_hop",           type=int, default=1,
                   help="k used at training time (cannot be inferred from the checkpoint)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model, K = _load_model(args.ckpt, n_heads=args.n_heads,
                           num_attn_layers=args.num_attn_layers,
                           attn_k_hop=args.attn_k_hop)
    device = torch.device("cpu")

    print(f"[attn] Loading data: {args.case_name}")
    from opfdata_pipeline import make_opfdata_loaders
    _, _, _, test_loader = make_opfdata_loaders(
        args.opfdata_root, args.case_name, batch_size=1,
        max_train=1, max_valid=1, max_test=args.n_scenarios,
        num_workers=0,
    )

    attn_all   = []
    loading_all = []
    records     = []
    pos         = None
    G_net       = None

    cs_idx = (args.case_study_scenario - 1) if args.case_study_scenario else None

    for i, batch in enumerate(test_loader):
        if i >= args.n_scenarios:
            break
        print(f"[attn] Scenario {i+1}/{args.n_scenarios} ...", end="  ", flush=True)
        try:
            rec = get_attention_and_loading(model, batch, device)
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        attn_all.append(rec["attn_final"])
        loading_all.append(rec["loading"])
        records.append(rec)
        print(f"max_loading={rec['loading'].max():.3f}  max_attn={rec['attn_final'].max():.4f}")

        # Build layout once (topology is fixed)
        if pos is None:
            G_net, pos = build_network_layout(
                rec["f_buses"], rec["t_buses"],
                rec["n_nodes"], layout=args.network_layout,
            )

        # Animated GIF for first n_animate scenarios
        if i < args.n_animate and rec["attn_per_iter"]:
            gif_path = os.path.join(args.out_dir,
                                    f"attention_newton_animation_sc{i+1}.gif")
            cname = args.case_name.replace("pglib_opf_", "").replace("_ieee", "")
            animate_newton_attention(
                rec["attn_per_iter"], rec["f_buses"], rec["t_buses"],
                rec["n_nodes"], rec["V_pred"], pos, gif_path,
                title=f"{cname} · scenario {i+1}",
            )

        # Case study
        if cs_idx is not None and i == cs_idx:
            plot_case_study(rec, pos, G_net, i, args.out_dir)

    if not attn_all:
        print("[attn] No valid scenarios — exiting.")
        return

    # Scatter plot + correlations
    rho, r = plot_attention_vs_congestion(attn_all, loading_all, args.out_dir)
    print(f"[attn] Global Spearman ρ={rho:.4f}  Pearson r={r:.4f}")

    # Boxplot by bus type
    plot_attention_by_bus_type(records, args.out_dir)

    # Per-scenario Spearman
    from scipy.stats import spearmanr, pearsonr
    per_sc = []
    for a, l in zip(attn_all, loading_all):
        mask = np.isfinite(a) & np.isfinite(l) & (l > 0)
        if mask.sum() > 2:
            rho_i, _ = spearmanr(a[mask], l[mask])
            r_i, _   = pearsonr(a[mask], l[mask])
            per_sc.append({"spearman": float(rho_i), "pearson": float(r_i)})

    results = {
        "case_name":        args.case_name,
        "model_ckpt":       args.ckpt,
        "n_scenarios":      len(attn_all),
        "global_spearman":  rho,
        "global_pearson":   r,
        "per_scenario":     per_sc,
    }
    json_path = os.path.join(args.out_dir, "attention_lmp_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[attn] Results saved: {json_path}")
    print("[attn] Done.")


if __name__ == "__main__":
    main()
