"""
Multi-hop influence analysis for PIGNN-Attn-LS.

Supervisor question:
    "For a particular target bus, which other buses have the greatest influence
    on its predicted voltage or generator dispatch, and how does that influence
    change with graph distance?"

Method:
    Gradient-based influence.  For a target bus t and predicted output y_hat_t
    (voltage magnitude or dispatcher output), the influence of bus j is:

        I(j -> t) = || dy_hat_t / dV0_j ||_2

    where V0_j = [V_mag_j, theta_j] is the initial voltage state for bus j.
    Buses are then grouped by shortest-path graph distance h from the target:

        I_bar(h) = mean_{j: d(j,t)=h}  I(j -> t)

    The normalised profile  I_bar(h) / I_bar(1)  shows how fast information
    decays with hop distance in the K=30 layer GNN.

Outputs in <out_dir>/:
    multihop_summary.json           per-bus hop profiles
    multihop_influence.png / .pdf   bar chart: normalised influence vs hop
    network_influence_bus<N>.png    network map coloured by influence (per target)

Usage (run from PIGNN-Attn-LS-PPC/):
    python analyze_multihop_influence.py \\
        --ckpt results/ckpt/tinyx/pignn_dhi32_p2_case118_best_feas.pt \\
        --opfdata_root ./opfdata \\
        --case_name pglib_opf_case118_ieee \\
        --n_scenarios 100 \\
        --target_buses 59 46 49 31 \\
        --out_dir results/xai_multihop/dhi32_p2
"""

from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # éviter crash OpenMP sur Windows

import numpy as np
import torch


# ── model loading ─────────────────────────────────────────────────────────────

def load_model(ckpt_path, K, d, d_hi, n_heads, num_attn_layers):
    from GNSMsg_SelfAttention_armijo_opf import GNSMsg_EdgeSelfAttn_OPF
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    # Infer architecture from checkpoint to avoid dim mismatch
    d_hi = state['in_proj.weight'].shape[0]
    d    = state['m_head.0.weight'].shape[0]
    K    = sum(1 for k in state if k.startswith('m_head.') and k.endswith('.weight'))
    model = GNSMsg_EdgeSelfAttn_OPF(
        d=d, d_hi=d_hi, K=K, n_heads=n_heads,
        num_attn_layers=num_attn_layers,
        pinn=True, use_armijo=True, armijo_mode="geometric_safe",
        use_global_attn=False,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_gridfm_model(ckpt_path, hidden_size=48, heads=8, num_layers=12):
    from train_valid_test_gridfm import GridFMHeteroSurrogate
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    # Infer architecture from checkpoint
    input_bus_dim = state['input_proj_bus.0.weight'].shape[1]
    input_gen_dim = state['input_proj_gen.0.weight'].shape[1]
    edge_dim      = state['input_proj_edge.0.weight'].shape[1]
    hidden_size   = state['input_proj_bus.0.weight'].shape[0]
    model = GridFMHeteroSurrogate(
        input_bus_dim=input_bus_dim, input_gen_dim=input_gen_dim, edge_dim=edge_dim,
        hidden_size=hidden_size, heads=heads, num_layers=num_layers,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ── graph distances ───────────────────────────────────────────────────────────

def build_graph_distances(n_nodes, branch_f, branch_t):
    """BFS all-pairs shortest-path distances (0-indexed bus IDs)."""
    import networkx as nx
    G   = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    fb  = branch_f.cpu().numpy().astype(int)
    tb  = branch_t.cpu().numpy().astype(int)
    for f, t in zip(fb, tb):
        if f != t:
            G.add_edge(f, t)
    # nx returns a generator of dicts; materialise once
    dist = {src: lengths for src, lengths in nx.all_pairs_shortest_path_length(G)}
    return dist, G


# ── gradient-based influence ──────────────────────────────────────────────────

def _forward_with_grad(model, batch, device, V0_leaf):
    """Run the OPF forward pass with V0_leaf as the differentiable input."""
    from opf_task import opf_decision_space
    from train_valid_test_pignn_opf import branch_rows_from_opfdata

    bd       = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items() if k != "hetero"}
    hb       = batch["hetero"].to(device)
    space    = opf_decision_space(bd, batch["sizes"], device)
    Y        = bd["Ybus"]
    S_load   = bd["S_start"]
    bus_type = bd["bus_type"].reshape(1, -1)
    ctrl     = space["Gen_controllable"].to(torch.bool)
    vmin     = space.get("Bus_vmin")
    vmax     = space.get("Bus_vmax")
    br       = branch_rows_from_opfdata(hb, device)

    result = model(
        bus_type=bus_type,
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
        Y=Y, S=S_load, V0=V0_leaf,
        ctrl_mask=ctrl.reshape(1, -1),
        ref_mask=(bus_type == 3),
        n_nodes_per_graph=batch["sizes"].to(device),
        v_min=(vmin.reshape(1, -1).float() if vmin is not None else None),
        v_max=(vmax.reshape(1, -1).float() if vmax is not None else None),
        return_attn=False,
    )
    out = result[0]
    if out.dim() == 3:
        out = out.squeeze(0)   # (N, 2): [v_mag, theta] or [v, theta, pg, qg, ...]
    return out, space, ctrl


def compute_influence(model, batch, device, target_bus, output_dim=0):
    """
    Gradient of out[target_bus, output_dim] w.r.t. V0 of every bus.

    output_dim=0 → voltage magnitude (always available)
    output_dim=2 → active dispatch (only present when gen head is active; use 0 as fallback)

    Returns: influence (N,) float32 numpy, or None on failure.
    """
    bd   = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items() if k != "hetero"}
    V0   = bd["V_start"].float().clone().detach().requires_grad_(True)

    try:
        out, space, ctrl = _forward_with_grad(model, batch, device, V0)
    except Exception as e:
        print(f"    forward ERROR: {e}")
        return None

    if output_dim >= out.shape[-1]:
        output_dim = 0              # fallback: voltage mag

    scalar = out[target_bus, output_dim]
    try:
        scalar.backward()
    except Exception as e:
        print(f"    backward ERROR: {e}")
        return None

    if V0.grad is None:
        return None

    # Gradient norm over [v_mag, theta] for each bus → (N,) influence
    # V0.grad shape may be (B, N, 2) with B=1; squeeze the batch dim
    grad = V0.grad.detach()
    if grad.dim() == 3:
        grad = grad.squeeze(0)   # (N, 2)
    influence = grad.norm(dim=-1).cpu().numpy().astype(np.float32)
    return influence


def compute_influence_gridfm(model, batch, device, target_bus, output_dim=0):
    """
    Gradient of GridFM output[target_bus, output_dim] w.r.t. bus input features.

    Uses x_dict["bus"] (N, 15) as the differentiable input; influence per bus
    is the Frobenius norm of the gradient over all 15 feature dimensions.

    Returns: influence (N,) float32 numpy, or None on failure.
    """
    from opfdata_pipeline import to_gridfm_inputs
    try:
        x_dict, edge_index_dict, edge_attr_dict = to_gridfm_inputs(batch, device)
    except Exception as e:
        print(f"    gridfm input ERROR: {e}")
        return None

    x_bus_leaf = x_dict["bus"].float().clone().detach().requires_grad_(True)
    x_dict_diff = {**x_dict, "bus": x_bus_leaf}

    try:
        with torch.enable_grad():
            V = model(x_dict_diff, edge_index_dict, edge_attr_dict)
            out = V.squeeze(0)   # (N, 2)
            if output_dim >= out.shape[-1]:
                output_dim = 0
            scalar = out[target_bus, output_dim]
            scalar.backward()
    except Exception as e:
        print(f"    gridfm forward/backward ERROR: {e}")
        return None

    if x_bus_leaf.grad is None:
        return None

    grad = x_bus_leaf.grad.detach()   # (N, 15)
    influence = grad.norm(dim=-1).cpu().numpy().astype(np.float32)
    return influence


# ── aggregation ───────────────────────────────────────────────────────────────

def aggregate_by_hop(influence, dist, target_bus, max_hop):
    """Group influence scores by hop distance; return (hop_mean, hop_count)."""
    buckets = {h: [] for h in range(1, max_hop + 1)}
    target_dists = dist.get(target_bus, {})
    for bus_j, infl in enumerate(influence):
        if bus_j == target_bus:
            continue
        h = target_dists.get(bus_j)
        if h is not None and 1 <= h <= max_hop:
            buckets[h].append(float(infl))

    hop_mean  = {h: (float(np.mean(v)) if v else 0.0) for h, v in buckets.items()}
    hop_count = {h: len(v)                              for h, v in buckets.items()}
    return hop_mean, hop_count


# ── plotting ──────────────────────────────────────────────────────────────────

PALETTE = ["#2E6BAD", "#E07B39", "#3A9E6A", "#C0392B"]


def plot_hop_profiles(summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    buses_1idx = list(summary["results"].keys())
    n          = len(buses_1idx)
    fig, axes  = plt.subplots(1, n, figsize=(4.2 * n, 4.0), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, bus_str, color in zip(axes, buses_1idx, PALETTE):
        res  = summary["results"][bus_str]
        data = res["hop_mean_voltage"]
        hops = sorted(int(h) for h in data.keys() if data[h] > 0)
        if not hops:
            ax.set_title(f"Bus {bus_str} (no data)")
            continue
        vals = [data[str(h)] for h in hops]
        norm = vals[0] if vals[0] > 1e-12 else 1.0
        vals_norm = [v / norm for v in vals]

        ax.bar(hops, vals_norm, color=color, alpha=0.85, zorder=3)
        ax.axhline(y=0, color="#aaa", linewidth=0.8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Hop distance from target bus", fontsize=9)
        if bus_str == buses_1idx[0]:
            ax.set_ylabel(r"Normalised influence $\bar{I}(h)$", fontsize=9)
        ax.set_title(f"Bus {bus_str}", fontsize=11, fontweight="bold")
        ax.set_xticks(hops)
        ax.set_ylim(bottom=0)

    n_sc  = summary.get("n_scenarios_completed", summary.get("n_scenarios", "?"))
    cname = summary.get("case_name", "").replace("pglib_opf_", "").replace("_ieee", "").replace("_goc", "")
    mlabel = summary.get("model", "pignn").upper()
    fig.suptitle(
        f"Multi-hop gradient influence on voltage prediction\n"
        f"IEEE {cname} · {mlabel} · {n_sc} scenarios",
        fontsize=10, fontweight="bold"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"multihop_influence.{ext}")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[multihop] Saved: {path}")
    plt.close()


def _get_pos(G, layout):
    import networkx as nx
    if layout == "kamada_kawai":
        return nx.kamada_kawai_layout(G)
    elif layout == "circular":
        return nx.circular_layout(G)
    return nx.spring_layout(G, seed=42)


def animate_hop_propagation(hop_acc, dist, G, target_bus, bus_str, n_nodes,
                             layout, out_dir, max_hop=10):
    """
    GIF: each frame h shows all buses coloured by their mean influence at exactly
    hop h from target_bus.  Buses at other hops are shown in grey.
    This visualises how gradient information 'propagates' through the graph.
    """
    try:
        import networkx as nx
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        from matplotlib.colors import Normalize
        from matplotlib.animation import FuncAnimation
    except ImportError:
        return

    pos = _get_pos(G, layout)
    cmap = cm.YlOrRd

    # Collect mean influence per bus from accumulated hop data
    # hop_acc[target_bus_0][h] = list of hop-mean values (over scenarios)
    # We need per-bus influence: use dist to know which buses are at each hop
    # Build hop membership
    target_dists = dist.get(target_bus, {})
    bus_hop = {j: target_dists.get(j) for j in range(n_nodes)}

    # For each hop h, compute the mean influence of buses at that hop
    hop_vals = {}
    for h in range(1, max_hop + 1):
        vals = hop_acc[target_bus].get(h, [])
        hop_vals[h] = float(np.mean(vals)) if vals else 0.0

    frames = [h for h in range(1, max_hop + 1) if hop_vals[h] > 0]
    if not frames:
        return

    global_max = max(hop_vals[h] for h in frames) + 1e-12
    norm = Normalize(vmin=0, vmax=global_max)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis("off")

    def _draw(h):
        ax.cla()
        ax.axis("off")
        node_colors = []
        node_sizes  = []
        for j in range(n_nodes):
            if j == target_bus:
                node_colors.append("#FFD700")
                node_sizes.append(220)
            elif bus_hop.get(j) == h:
                node_colors.append(cmap(norm(hop_vals[h])))
                node_sizes.append(70)
            else:
                node_colors.append("#D0D0D0")
                node_sizes.append(30)

        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.2,
                               edge_color="#aaa", width=0.5)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=node_sizes, alpha=0.9)

        ax.set_title(
            f"Influence propagation — Bus {bus_str} (target ★)\n"
            f"Hop h={h}  |  mean influence={hop_vals[h]:.4f}",
            fontsize=10, fontweight="bold",
        )
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

    anim = FuncAnimation(fig, _draw, frames=frames, interval=200, repeat=True)
    out_path = os.path.join(out_dir, f"hop_animation_bus{bus_str}.gif")
    anim.save(out_path, writer="pillow", fps=5)
    plt.close()
    print(f"[multihop] Saved animation: {out_path}")


def plot_network_map(influence, G, target_bus, n_nodes, bus_str, out_dir,
                     layout="spring"):
    """Network layout coloured by influence strength for a single target bus."""
    try:
        import networkx as nx
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        from matplotlib.colors import Normalize
    except ImportError:
        return

    pos    = _get_pos(G, layout)
    norm_i = influence / (influence.max() + 1e-12)

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap    = cm.YlOrRd
    norm    = Normalize(vmin=0, vmax=1)
    node_colors = [cmap(norm_i[j]) for j in range(n_nodes)]

    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, edge_color="#aaa", width=0.6)
    sc = nx.draw_networkx_nodes(G, pos, ax=ax, node_color=norm_i,
                                cmap=cmap, vmin=0, vmax=1,
                                node_size=60, alpha=0.9)
    # Highlight target bus
    nx.draw_networkx_nodes(G, pos, nodelist=[target_bus], ax=ax,
                           node_color=["#FFD700"], node_size=200,
                           edgecolors="black", linewidths=1.5)
    ax.annotate(f"Bus {bus_str}", xy=pos[target_bus],
                xytext=(pos[target_bus][0] + 0.04, pos[target_bus][1] + 0.04),
                fontsize=9, fontweight="bold")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Normalised influence", fontsize=9)

    ax.set_title(f"Influence on Bus {bus_str} (target)\n"
                 f"IEEE case118, PIGNN-dhi32", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    path = os.path.join(out_dir, f"network_influence_bus{bus_str}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[multihop] Saved: {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Multi-hop influence analysis (PIGNN or GridFM)")
    p.add_argument("--ckpt",            required=True,
                   help="Path to trained checkpoint (.pt)")
    p.add_argument("--opfdata_root",    required=True,
                   help="Root directory of OPFData (parent of <case_name>/)")
    p.add_argument("--case_name",       default="pglib_opf_case118_ieee")
    p.add_argument("--n_scenarios",     type=int, default=100,
                   help="Number of test scenarios to average over")
    p.add_argument("--target_buses",    type=int, nargs="+",
                   default=[59, 46, 49, 31],
                   help="Target bus numbers (1-indexed, as in MATPOWER)")
    p.add_argument("--out_dir",         default="results/xai_multihop/dhi32_p2")
    p.add_argument("--max_hop",         type=int, default=10)
    # Model selection
    p.add_argument("--model",           choices=["pignn", "gridfm"], default="pignn")
    # PIGNN arch
    p.add_argument("--K",               type=int, default=30)
    p.add_argument("--d",               type=int, default=4)
    p.add_argument("--d_hi",            type=int, default=32)
    p.add_argument("--n_heads",         type=int, default=4)
    p.add_argument("--num_attn_layers", type=int, default=1)
    # GridFM arch
    p.add_argument("--gridfm_hidden_size", type=int, default=48)
    p.add_argument("--gridfm_heads",       type=int, default=8)
    p.add_argument("--gridfm_num_layers",  type=int, default=12)
    # Visualisation
    p.add_argument("--network_layout",     choices=["spring", "kamada_kawai", "circular"],
                   default="spring",
                   help="NetworkX layout algorithm for network map and animations")
    p.add_argument("--animate",            action="store_true",
                   help="Produce animated GIF of hop-propagation for each target bus")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Convert 1-indexed bus numbers to 0-indexed
    target_buses_0 = [b - 1 for b in args.target_buses]

    model_label = args.model.upper()
    print(f"[multihop] Loading {model_label} model: {args.ckpt}")
    if args.model == "gridfm":
        model = load_gridfm_model(
            args.ckpt,
            hidden_size=args.gridfm_hidden_size,
            heads=args.gridfm_heads,
            num_layers=args.gridfm_num_layers,
        )
        _compute_influence = compute_influence_gridfm
    else:
        model = load_model(args.ckpt, args.K, args.d, args.d_hi,
                           args.n_heads, args.num_attn_layers)
        _compute_influence = compute_influence

    print(f"[multihop] Loading data: {args.case_name}")
    from opfdata_pipeline import make_opfdata_loaders
    _, _, _, test_loader = make_opfdata_loaders(
        args.opfdata_root, args.case_name, batch_size=1,
        max_train=1, max_valid=1, max_test=args.n_scenarios,
        num_workers=0,
    )

    device = torch.device("cpu")

    # Accumulators: target_bus_0idx -> hop -> list[float]
    hop_acc = {b: {h: [] for h in range(1, args.max_hop + 1)} for b in target_buses_0}
    infl_acc = {b: None for b in target_buses_0}   # for network map
    dist = None
    G    = None
    n_nodes_global = None

    print(f"[multihop] Analysing {args.n_scenarios} scenarios, "
          f"target buses {args.target_buses} ...")

    n_ok = 0
    for i, batch in enumerate(test_loader):
        if i >= args.n_scenarios:
            break

        # Build graph topology on first scenario (fixed topology per case)
        if dist is None:
            n_nodes_global = int(batch["sizes"].sum().item())
            if args.model == "gridfm":
                Y = batch["Ybus"].squeeze(0)
                rows, cols = torch.triu_indices(Y.shape[0], Y.shape[1], offset=1)
                mask = Y[rows, cols].abs() > 1e-10
                branch_f = rows[mask]
                branch_t = cols[mask]
            else:
                from train_valid_test_pignn_opf import branch_rows_from_opfdata
                hb = batch["hetero"].to(device)
                br = branch_rows_from_opfdata(hb, device)
                branch_f = br["Branch_f_bus"].squeeze(0)
                branch_t = br["Branch_t_bus"].squeeze(0)
            dist, G = build_graph_distances(n_nodes_global, branch_f, branch_t)
            print(f"[multihop] Graph: {n_nodes_global} buses, "
                  f"{G.number_of_edges()} undirected edges")

        scenario_ok = True
        for tb in target_buses_0:
            influence = _compute_influence(model, batch, device, tb, output_dim=0)
            if influence is None:
                scenario_ok = False
                break
            hop_mean, hop_count = aggregate_by_hop(influence, dist, tb, args.max_hop)
            for h in range(1, args.max_hop + 1):
                if hop_count[h] > 0:
                    hop_acc[tb][h].append(hop_mean[h])
            # Accumulate mean influence map for network plot
            if infl_acc[tb] is None:
                infl_acc[tb] = influence.copy()
            else:
                infl_acc[tb] += influence

        if scenario_ok:
            n_ok += 1
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{args.n_scenarios} done  ({n_ok} ok)")

    print(f"[multihop] Completed: {n_ok} valid scenarios")

    # Finalise per-bus statistics
    results_json = {}
    for tb, bus_1 in zip(target_buses_0, args.target_buses):
        hop_mean_final  = {}
        hop_count_final = {}
        hop_std_final   = {}
        for h in range(1, args.max_hop + 1):
            vals = hop_acc[tb][h]
            hop_mean_final[str(h)]  = float(np.mean(vals)) if vals else 0.0
            hop_std_final[str(h)]   = float(np.std(vals))  if vals else 0.0
            hop_count_final[str(h)] = len(vals)
        results_json[str(bus_1)] = {
            "hop_mean_voltage":  hop_mean_final,
            "hop_std_voltage":   hop_std_final,
            "hop_count":         hop_count_final,
            "n_scenarios":       n_ok,
        }

    summary = {
        "case_name":              args.case_name,
        "model":                  args.model,
        "model_ckpt":             args.ckpt,
        "n_scenarios":            args.n_scenarios,
        "n_scenarios_completed":  n_ok,
        "target_buses_1indexed":  args.target_buses,
        "max_hop":                args.max_hop,
        "results":                results_json,
    }
    json_path = os.path.join(args.out_dir, "multihop_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[multihop] Summary saved: {json_path}")

    # Plots
    plot_hop_profiles(summary, args.out_dir)

    if G is not None and n_nodes_global is not None:
        for tb, bus_1 in zip(target_buses_0, args.target_buses):
            if infl_acc[tb] is not None:
                mean_infl = infl_acc[tb] / max(n_ok, 1)
                plot_network_map(mean_infl, G, tb, n_nodes_global, str(bus_1),
                                 args.out_dir, layout=args.network_layout)
        if args.animate:
            for tb, bus_1 in zip(target_buses_0, args.target_buses):
                animate_hop_propagation(
                    hop_acc, dist, G, tb, str(bus_1), n_nodes_global,
                    args.network_layout, args.out_dir, max_hop=args.max_hop,
                )

    print("[multihop] Done.")


if __name__ == "__main__":
    main()
