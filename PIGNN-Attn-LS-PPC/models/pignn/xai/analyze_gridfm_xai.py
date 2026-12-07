#!/usr/bin/env python3
"""
XAI complet pour GridFM — même batterie d'analyses que PIGNN.

  1. Topologie       : Spearman ρ(attn_bus, degree/betweenness/diag_Zbus/closeness/PTDF)
  2. Économie LMP    : Spearman ρ(attn_bus, c1_bus proxy-LMP)
  3. Spécialisation  : ρ par tête d'attention
  4. Coût driver     : attn vs cost_contribution, marginal_cost, merit order
  5. Visualisation   : carte réseau case118 + attention overlay (6 scénarios clés)

Mécanisme d'extraction :
  TransformerConv (PyG) stocke self._alpha (E_bb, H) après chaque forward.
  HeteroConv stocke ses sous-convolutions dans un ModuleDict avec des clés
  de la forme "bus__connects__bus" (tirets bas doubles).

Usage:
  python analyze_gridfm_xai.py \\
    --ckpt results/ckpt/tinyx/gridfm_case118_best.pt \\
    --opfdata_root opfdata \\
    --case_name pglib_opf_case118_ieee \\
    --n_scenarios 100 \\
    --out_dir results/xai/gridfm_baseline/case118
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
for _p in [str(_ROOT), str(_ROOT / "shared"),
           str(_ROOT / "models" / "pignn"),
           str(_ROOT / "models" / "pignn" / "xai"),
           str(_ROOT / "models" / "gridfm")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import networkx as nx

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# ─────────────────────────────────────────────────────────────────────────────
# Topologie réseau
# ─────────────────────────────────────────────────────────────────────────────

def build_topology_metrics(f_buses, t_buses, n_nodes, bus_type_arr,
                           Y_complex=None):
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for fi, ti in zip(f_buses, t_buses):
        G.add_edge(int(fi), int(ti))

    degree = np.array([G.degree(i) for i in range(n_nodes)], dtype=np.float32)
    degree_norm = degree / (degree.max() + 1e-12)

    bc = nx.betweenness_centrality(G, normalized=True)
    betweenness = np.array([bc.get(i, 0.0) for i in range(n_nodes)], dtype=np.float32)

    cc = nx.closeness_centrality(G)
    closeness = np.array([cc.get(i, 0.0) for i in range(n_nodes)], dtype=np.float32)

    slack_buses = [i for i in range(n_nodes) if int(bus_type_arr[i]) == 3]
    slack = slack_buses[0] if slack_buses else 0
    lengths = nx.single_source_shortest_path_length(G, slack)
    dist_arr = np.array([lengths.get(i, n_nodes) for i in range(n_nodes)], dtype=np.float32)
    max_d = dist_arr.max()
    dist_to_slack = (max_d - dist_arr) / (max_d + 1e-12)

    elec_influence = np.zeros(n_nodes, dtype=np.float32)
    diag_Zbus = np.zeros(n_nodes, dtype=np.float32)
    if Y_complex is not None:
        try:
            Bbus = -Y_complex.imag.astype(np.float64)
            idx = [i for i in range(n_nodes) if i != slack]
            Bbus_red = Bbus[np.ix_(idx, idx)]
            try:
                Binv = np.linalg.inv(Bbus_red)
            except np.linalg.LinAlgError:
                Binv = np.linalg.pinv(Bbus_red)
            n_br = len(f_buses)
            Bf = np.zeros((n_br, n_nodes), dtype=np.float64)
            for l, (fi, ti) in enumerate(zip(f_buses, t_buses)):
                Bf[l, int(fi)] += 1.0
                Bf[l, int(ti)] -= 1.0
            Bf_red = Bf[:, idx]
            PTDF = Bf_red @ Binv
            elec_full = np.zeros(n_nodes, dtype=np.float32)
            for j_red, j_full in enumerate(idx):
                elec_full[j_full] = float(np.abs(PTDF[:, j_red]).sum())
            elec_influence = elec_full / (elec_full.max() + 1e-12)
        except Exception as exc:
            print(f"  PTDF failed: {exc}")
        try:
            Zbus = np.linalg.inv(Y_complex.astype(np.complex128))
            zii = np.abs(np.diag(Zbus)).astype(np.float32)
            diag_Zbus = 1.0 / (zii + 1e-6)
            diag_Zbus = diag_Zbus / (diag_Zbus.max() + 1e-12)
        except Exception as exc:
            print(f"  Zbus failed: {exc}")

    return {
        "degree":         degree_norm,
        "betweenness":    betweenness,
        "closeness":      closeness,
        "dist_to_slack":  dist_to_slack,
        "elec_influence": elec_influence,
        "diag_Zbus":      diag_Zbus,
    }


def _spearman(a, b):
    rho, _ = spearmanr(a, b)
    return float(rho) if np.isfinite(rho) else 0.0


def _pearson(a, b):
    a, b = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ─────────────────────────────────────────────────────────────────────────────
# Chargement modèle GridFM
# ─────────────────────────────────────────────────────────────────────────────

def load_gridfm(ckpt_path):
    from train_valid_test_gridfm import GridFMHeteroSurrogate
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    input_bus_dim = state["input_proj_bus.0.weight"].shape[1]
    input_gen_dim = state["input_proj_gen.0.weight"].shape[1]
    edge_dim      = state["input_proj_edge.0.weight"].shape[1]
    hidden_size   = state["input_proj_bus.0.weight"].shape[0]
    num_layers = sum(1 for k in state if k.startswith("norms_bus.") and k.endswith(".weight"))
    norm_dim = state["norms_bus.0.weight"].shape[0]
    heads = norm_dim // hidden_size
    radial_skip = "raw_skip_proj.weight" in state
    out_bus_dim = state["mlp_bus.3.weight"].shape[0]

    model = GridFMHeteroSurrogate(
        input_bus_dim=input_bus_dim, input_gen_dim=input_gen_dim,
        edge_dim=edge_dim, hidden_size=hidden_size, heads=heads,
        num_layers=num_layers, radial_skip=radial_skip, out_bus_dim=out_bus_dim,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[gridfm] loaded: hidden={hidden_size}, heads={heads}, "
          f"layers={num_layers}, radial_skip={radial_skip}")
    return model, heads, num_layers


# ─────────────────────────────────────────────────────────────────────────────
# Extraction attention + forward
# ─────────────────────────────────────────────────────────────────────────────

_BB_TUPLE = ("bus", "connects", "bus")
_BB_STR   = "bus__connects__bus"   # format ModuleDict strings (PyG >= 2.2)


def _get_bb_conv(layer):
    """Renvoie le TransformerConv bus-bus depuis un HeteroConv layer.

    PyG stocke les convolutions dans layer.convs (dict avec clés tuple ou
    ModuleDict avec clés string selon la version).
    ModuleDict n'a PAS de méthode .get() → __getitem__ + try/except.
    """
    md = layer.convs
    # 1) Essai clé tuple (PyG plain dict ou >= 2.3)
    try:
        return md[_BB_TUPLE]
    except (KeyError, TypeError):
        pass
    # 2) Essai clé string (PyG 2.1–2.2 ModuleDict)
    try:
        return md[_BB_STR]
    except (KeyError, TypeError):
        pass
    # 3) Itération de secours — cherche conv avec 2× "bus" sans "gen"
    for k in md:
        k_str = "__".join(k) if isinstance(k, (list, tuple)) else str(k)
        if k_str == _BB_STR:
            return md[k]
    return None


def patch_gridfm_for_attention(model):
    """
    Monkey-patch chaque TransformerConv bus-bus pour capturer l'attention.

    Dans les versions récentes de PyG, TransformerConv stocke self._alpha
    SEULEMENT quand return_attention_weights=True est passé à forward().
    HeteroConv ne le passe jamais → _alpha reste None.

    Solution : on remplace conv.forward par un wrapper qui :
      1. Appelle l'original avec return_attention_weights=True
      2. Stocke alpha dans conv._alpha
      3. Renvoie uniquement le tenseur output (pas le tuple) pour que
         HeteroConv ne soit pas perturbé.

    Appeler restore_gridfm_patches() pour restaurer les forwards originaux.
    """
    patched = []
    for layer in model.layers:
        conv_bb = _get_bb_conv(layer)
        if conv_bb is None:
            continue
        # Éviter le double-patch
        if hasattr(conv_bb, "_original_forward"):
            continue

        original_forward = conv_bb.forward
        conv_bb._original_forward = original_forward

        def _make_wrapper(conv, orig):
            def wrapped(*args, **kwargs):
                kwargs.pop("return_attention_weights", None)
                try:
                    result = orig(*args, return_attention_weights=True, **kwargs)
                    if isinstance(result, tuple) and len(result) == 2:
                        out, payload = result
                        if isinstance(payload, tuple):
                            _, alpha = payload  # (edge_index, alpha)
                        else:
                            alpha = payload
                        conv._alpha = alpha.detach() if hasattr(alpha, "detach") else alpha
                        return out
                except TypeError:
                    pass
                # Fallback : appel sans return_attention_weights
                return orig(*args, **kwargs)
            return wrapped

        conv_bb.forward = _make_wrapper(conv_bb, original_forward)
        patched.append(conv_bb)

    return patched


def restore_gridfm_patches(model):
    """Restaure les forward originaux après extraction d'attention."""
    for layer in model.layers:
        conv_bb = _get_bb_conv(layer)
        if conv_bb is not None and hasattr(conv_bb, "_original_forward"):
            conv_bb.forward = conv_bb._original_forward
            del conv_bb._original_forward


def extract_gridfm_attention(model, batch, device, return_per_head=False):
    """
    Forward GridFM + extraction attention TransformerConv bus-bus.

    Suppose que patch_gridfm_for_attention(model) a déjà été appelé une fois
    (fait en début de main() pour patcher tous les forwards).

    Retourne:
        attn_bus       (N,) — attention moyenne par bus (toutes couches + têtes)
        attn_bus_heads (N, H) — par tête (si return_per_head=True), sinon None
        f_branches / t_branches — branches réseau OPF (depuis Ybus)
        n_nodes        int
        c1_bus         (N,) float  — c1 proxy LMP (0 pour non-générateur)
        V_pred         (N, 2) float — [v_mag, theta] prédit
        space          dict  — OPF space (pour compute_bus_economics)
        Y, S_load      tenseurs Ybus, S_start
        edge_index_bb  (2, E) — indices edges bus-bus
    """
    from opfdata_pipeline import to_gridfm_inputs
    from train_valid_test_pignn_opf import branch_rows_from_opfdata
    from opf_task import opf_decision_space

    bd = {k: v for k, v in batch.items() if k != "hetero"}
    hb = batch["hetero"]
    device_bd = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in bd.items()}

    space  = opf_decision_space(device_bd, batch["sizes"], device)
    Y      = device_bd["Ybus"]
    S_load = device_bd["S_start"]

    x_dict, edge_index_dict, edge_attr_dict = to_gridfm_inputs(batch, device)
    n_nodes = x_dict["bus"].shape[0]
    ei_bb   = edge_index_dict[("bus", "connects", "bus")].cpu()   # (2, E_bb)

    with torch.no_grad():
        V_out = model(x_dict, edge_index_dict, edge_attr_dict)  # (1, N, 2) ou (N, 2)

    V_pred = V_out.squeeze(0).cpu().numpy().astype(np.float32)   # (N, 2)

    # Collecter _alpha depuis chaque couche (peuplé par patch_gridfm_for_attention)
    all_alpha = []
    for layer in model.layers:
        conv_bb = _get_bb_conv(layer)
        if conv_bb is not None and hasattr(conv_bb, "_alpha") and conv_bb._alpha is not None:
            a = conv_bb._alpha.cpu().numpy()  # (E_bb, H)
            if a.ndim == 1:
                a = a[:, None]  # (E_bb, 1)
            all_alpha.append(a)

    if not all_alpha:
        raise RuntimeError(
            "Aucune attention extraite — patch_gridfm_for_attention non appelé, "
            "ou version de PyG incompatible.\n"
            f"  Clés HeteroConv : {list(model.layers[0].convs.keys())}\n"
            f"  Patchés : {[hasattr(_get_bb_conv(l), '_original_forward') for l in model.layers[:3]]}"
        )

    n_heads = all_alpha[0].shape[1]
    alpha_all = np.mean(all_alpha, axis=0)   # (E_bb, H) — moyenne sur couches

    # Bus-level : attention reçue par chaque bus (arêtes entrantes)
    E_bb    = ei_bb.shape[1]
    t_edges = ei_bb[1].numpy().astype(int)
    attn_bus_heads = np.zeros((n_nodes, n_heads), dtype=np.float32)
    cnt = np.zeros(n_nodes, dtype=np.float32)
    for e_idx in range(E_bb):
        t = t_edges[e_idx]
        attn_bus_heads[t] += alpha_all[e_idx]
        cnt[t] += 1
    cnt = np.maximum(cnt, 1)
    attn_bus_heads /= cnt[:, None]
    attn_bus = attn_bus_heads.mean(axis=-1)  # (N,)

    # Branches OPF (pour topologie et coût)
    br = branch_rows_from_opfdata(hb, device)
    f_br = br["Branch_f_bus"].squeeze(0).cpu().numpy().astype(int).tolist()
    t_br = br["Branch_t_bus"].squeeze(0).cpu().numpy().astype(int).tolist()

    # c1 bus-level proxy-LMP
    c1_bus = np.zeros(n_nodes, dtype=np.float32)
    if "Gen_cost_c1" in batch:
        ctrl = (batch["Gen_controllable"].squeeze(0) > 0).cpu().numpy().astype(bool)
        c1   = batch["Gen_cost_c1"].squeeze(0).cpu().numpy().astype(np.float32)
        c1_bus[ctrl] = c1[ctrl]

    if return_per_head:
        return attn_bus, attn_bus_heads, f_br, t_br, n_nodes, c1_bus, \
               V_pred, space, Y, S_load, ei_bb
    return attn_bus, None, f_br, t_br, n_nodes, c1_bus, \
           V_pred, space, Y, S_load, ei_bb


# ─────────────────────────────────────────────────────────────────────────────
# 1. Corrélation topologie
# ─────────────────────────────────────────────────────────────────────────────

def run_topology_analysis(model, loader, device, out_dir, n_scenarios):
    print("\n--- 1/5 : Topology-attention correlation ---")
    out_dir.mkdir(parents=True, exist_ok=True)
    topo = None
    bus_type_arr = None
    all_rho = {m: [] for m in
               ["degree", "betweenness", "closeness", "dist_to_slack",
                "elec_influence", "diag_Zbus"]}

    for i, batch in enumerate(loader):
        if i >= n_scenarios:
            break
        try:
            attn_bus, _, f_br, t_br, n_nodes, _, _, _, _, _, _ = \
                extract_gridfm_attention(model, batch, device)
        except Exception as e:
            print(f"  scénario {i}: erreur: {e}")
            continue

        if topo is None:
            bd = {k: v for k, v in batch.items() if k != "hetero"}
            bus_type_arr = bd["bus_type"].squeeze(0).cpu().numpy().astype(int)
            Y_np = None
            try:
                Y_np = bd["Ybus"].squeeze(0).numpy()
                if Y_np.ndim == 3:
                    Y_np = Y_np[0]
            except Exception:
                pass
            topo = build_topology_metrics(f_br, t_br, n_nodes, bus_type_arr, Y_complex=Y_np)
            print(f"  Topologie: {n_nodes} bus, {len(f_br)} branches")

        for m, arr in topo.items():
            all_rho[m].append(_spearman(attn_bus, arr))

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{n_scenarios} scénarios...")

    summary = {m: float(np.mean(v)) if v else 0.0 for m, v in all_rho.items()}
    print(f"\n  GridFM topology ρ :")
    for m, r in summary.items():
        print(f"    {m:<18}: {r:+.3f}")

    out_dir.joinpath("topology_xai_summary.json").write_text(
        json.dumps({"model": "gridfm", "n_scenarios": n_scenarios,
                    "metrics": summary,
                    "per_scenario": {m: v for m, v in all_rho.items()}}, indent=2))

    # Graphique
    fig, ax = plt.subplots(figsize=(8, 3.5))
    metrics = list(summary.keys())
    vals = [summary[m] for m in metrics]
    bars = ax.barh(metrics, vals,
                   color=["#2E6BAD" if v < 0 else "#E07B39" for v in vals])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Spearman ρ(attention_bus, métrique)")
    ax.set_title("GridFM : corrélation attention–topologie")
    for bar, v in zip(bars, vals):
        ax.text(v + (0.01 if v >= 0 else -0.01),
                bar.get_y() + bar.get_height() / 2,
                f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / "topology_correlation.png", dpi=150)
    plt.close()
    return summary, topo, bus_type_arr


# ─────────────────────────────────────────────────────────────────────────────
# 2. Corrélation LMP/économique
# ─────────────────────────────────────────────────────────────────────────────

def run_lmp_analysis(model, loader, device, out_dir, n_scenarios):
    print("\n--- 2/5 : Attention–LMP correlation ---")
    out_dir.mkdir(parents=True, exist_ok=True)
    rho_all, rho_gen = [], []

    for i, batch in enumerate(loader):
        if i >= n_scenarios:
            break
        try:
            attn_bus, _, _, _, n_nodes, c1_bus, _, _, _, _, _ = \
                extract_gridfm_attention(model, batch, device)
        except Exception as e:
            print(f"  scénario {i}: erreur: {e}")
            continue

        # Tous bus (y compris non-générateurs avec c1=0)
        rho_all.append(_spearman(attn_bus, c1_bus))

        # Seulement bus générateurs
        gen_mask = c1_bus > 0
        if gen_mask.sum() >= 2:
            rho_gen.append(_spearman(attn_bus[gen_mask], c1_bus[gen_mask]))

    mean_all = float(np.mean(rho_all)) if rho_all else float("nan")
    mean_gen = float(np.mean(rho_gen)) if rho_gen else float("nan")
    print(f"  ρ_LMP (tous bus)         = {mean_all:+.4f}")
    print(f"  ρ_LMP (bus générateurs)  = {mean_gen:+.4f}")

    result = {"model": "gridfm", "mean_rho_all_buses": mean_all,
              "mean_rho_gen_buses": mean_gen,
              "n_scenarios": len(rho_all),
              "per_scenario_all": rho_all, "per_scenario_gen": rho_gen}
    out_dir.joinpath("lmp_xai_summary.json").write_text(json.dumps(result, indent=2))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(rho_all, bins=20, color="#2E6BAD", edgecolor="white", label="tous bus", alpha=0.8)
    ax.hist(rho_gen, bins=15, color="#E07B39", edgecolor="white", label="générateurs", alpha=0.6)
    ax.axvline(mean_all, color="#2E6BAD", lw=2, ls="--",
               label=f"μ_all={mean_all:+.3f}")
    ax.axvline(mean_gen, color="#E07B39", lw=2, ls="--",
               label=f"μ_gen={mean_gen:+.3f}")
    ax.axvline(0, color="gray", lw=1, ls=":")
    ax.set_xlabel("Spearman ρ(attention_bus, c1_bus)")
    ax.set_title("GridFM : corrélation attention–coût marginal (proxy LMP)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_dir / "lmp_correlation.png", dpi=150)
    plt.close()
    return mean_all, mean_gen


# ─────────────────────────────────────────────────────────────────────────────
# 3. Spécialisation des têtes
# ─────────────────────────────────────────────────────────────────────────────

def run_head_specialization(model, loader, device, out_dir, n_heads,
                            topo, n_scenarios=50):
    print("\n--- 3/5 : Head specialization ---")
    out_dir.mkdir(parents=True, exist_ok=True)
    per_head = {h: {m: [] for m in
                    ["degree", "betweenness", "closeness", "dist_to_slack",
                     "elec_influence", "diag_Zbus"]}
                for h in range(n_heads)}

    topo_local = topo  # déjà calculé dans topology analysis

    for i, batch in enumerate(loader):
        if i >= n_scenarios:
            break
        try:
            _, attn_bus_heads, f_br, t_br, n_nodes, _, _, _, _, _, _ = \
                extract_gridfm_attention(model, batch, device, return_per_head=True)
        except Exception as e:
            print(f"  scénario {i}: erreur: {e}")
            continue

        if topo_local is None:
            bd = {k: v for k, v in batch.items() if k != "hetero"}
            bus_type_arr = bd["bus_type"].squeeze(0).cpu().numpy().astype(int)
            Y_np = None
            try:
                Y_np = bd["Ybus"].squeeze(0).numpy()
            except Exception:
                pass
            topo_local = build_topology_metrics(f_br, t_br, n_nodes, bus_type_arr,
                                                Y_complex=Y_np)

        for h in range(n_heads):
            head_attn = attn_bus_heads[:, h]
            for m, arr in topo_local.items():
                per_head[h][m].append(_spearman(head_attn, arr))

    head_summary = {}
    metrics_disp = ["degree", "betweenness", "closeness", "dist_to_slack",
                    "elec_influence", "diag_Zbus"]
    print(f"\n  {'':>6}  " + "  ".join(f"{m[:8]:>10}" for m in metrics_disp))
    for h in range(n_heads):
        means = {m: float(np.mean(v)) if v else 0.0 for m, v in per_head[h].items()}
        head_summary[f"head_{h}"] = means
        vals = [means.get(m, 0) for m in metrics_disp]
        print(f"  head {h}:  " + "  ".join(f"{v:+10.3f}" for v in vals))

    out_dir.joinpath("head_specialization_summary.json").write_text(
        json.dumps({"model": "gridfm", "n_heads": n_heads, "heads": head_summary}, indent=2))

    mat = np.array([[head_summary[f"head_{h}"].get(m, 0)
                     for m in metrics_disp] for h in range(n_heads)])
    fig, ax = plt.subplots(figsize=(9, max(3, n_heads * 0.6)))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(metrics_disp)))
    ax.set_xticklabels(metrics_disp, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n_heads))
    ax.set_yticklabels([f"head {h}" for h in range(n_heads)])
    for i in range(n_heads):
        for j in range(len(metrics_disp)):
            ax.text(j, i, f"{mat[i,j]:+.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, label="Spearman ρ")
    ax.set_title("GridFM : spécialisation des têtes d'attention")
    plt.tight_layout()
    fig.savefig(out_dir / "head_specialization.png", dpi=150)
    plt.close()
    return head_summary


# ─────────────────────────────────────────────────────────────────────────────
# 4. Analyse coût — ce qui driver le dispatch cost
# ─────────────────────────────────────────────────────────────────────────────

def compute_bus_economics(V_pred, space, Y, S_load, device):
    """Réplique compute_bus_economics de analyze_attention_cost.py pour GridFM."""
    from opf_task import opf_residual_and_violation
    # V_pred est numpy (N, 2) → convertir en tensor (1, N, 2) pour opf_residual
    V_t = torch.tensor(V_pred, dtype=torch.float32, device=device).unsqueeze(0)
    parts = opf_residual_and_violation(Y, V_t, S_load, space)
    gen_p = parts["gen_p"].to(torch.float64)
    ctrl  = parts["ctrl"]

    c1 = space.get("Gen_cost_c1")
    c2 = space.get("Gen_cost_c2")
    N  = gen_p.shape[0]

    if c1 is None:
        zeros = np.zeros(N, dtype=np.float32)
        return {"cost_contribution": zeros, "marginal_cost": zeros,
                "p_utilization": zeros, "gen_p": zeros,
                "is_ctrl": ctrl.cpu().numpy()}

    c1 = c1.to(torch.float64)
    cost_contr = c1 * gen_p
    if c2 is not None:
        cost_contr = cost_contr + c2.to(torch.float64) * gen_p * gen_p

    mc = c1.clone()
    if c2 is not None:
        mc = mc + 2.0 * c2.to(torch.float64) * gen_p

    p_max = space.get("Gen_p_max")
    p_util = torch.zeros_like(gen_p)
    if p_max is not None:
        active = ctrl & (p_max.to(torch.float64) > 1e-6)
        p_util[active] = (gen_p[active] / p_max.to(torch.float64)[active]).clamp(0, 1)

    mask_f = ctrl.to(torch.float64)
    return {
        "cost_contribution": (cost_contr * mask_f).cpu().float().numpy(),
        "marginal_cost":     (mc         * mask_f).cpu().float().numpy(),
        "p_utilization":     p_util.cpu().float().numpy(),
        "gen_p":             gen_p.cpu().float().numpy(),
        "is_ctrl":           ctrl.cpu().numpy(),
    }


def run_cost_analysis(model, loader, device, out_dir, n_scenarios):
    print("\n--- 4/5 : Cost driver analysis (attn vs economics) ---")
    out_dir.mkdir(parents=True, exist_ok=True)

    bus_attn_acc  = None
    cost_contr_acc = None
    mc_acc         = None
    p_util_acc     = None
    p_max_acc      = None
    gen_p_acc      = None
    ctrl_mask      = None
    n_acc          = 0
    r_cost_list, r_mc_list = [], []
    ctrl_idx_global = None

    for i, batch in enumerate(loader):
        if i >= n_scenarios:
            break
        try:
            attn_bus, _, _, _, n_nodes, _, V_pred, space, Y, S_load, _ = \
                extract_gridfm_attention(model, batch, device)
        except Exception as e:
            print(f"  scénario {i}: erreur: {e}")
            continue

        try:
            eco = compute_bus_economics(V_pred, space, Y, S_load, device)
        except Exception as e:
            print(f"  scénario {i}: économie erreur: {e}")
            continue

        # Accumulate (normalise attn par scénario)
        attn_norm = attn_bus / (attn_bus.sum() + 1e-12)

        if bus_attn_acc is None:
            bus_attn_acc   = np.zeros(n_nodes, dtype=np.float64)
            cost_contr_acc = np.zeros(n_nodes, dtype=np.float64)
            mc_acc         = np.zeros(n_nodes, dtype=np.float64)
            p_util_acc     = np.zeros(n_nodes, dtype=np.float64)
            gen_p_acc      = np.zeros(n_nodes, dtype=np.float64)
            ctrl_mask      = eco["is_ctrl"].astype(bool)

        bus_attn_acc   += attn_norm.astype(np.float64)
        cost_contr_acc += eco["cost_contribution"].astype(np.float64)
        mc_acc         += eco["marginal_cost"].astype(np.float64)
        p_util_acc     += eco["p_utilization"].astype(np.float64)
        gen_p_acc      += eco["gen_p"].astype(np.float64)
        ctrl_mask      |= eco["is_ctrl"].astype(bool)
        n_acc          += 1

        # Corrélation par scénario
        ctrl_i = eco["is_ctrl"].astype(bool)
        if ctrl_i.sum() >= 2:
            r_cost_list.append(_pearson(attn_norm[ctrl_i], eco["cost_contribution"][ctrl_i]))
            r_mc_list.append(_pearson(attn_norm[ctrl_i], eco["marginal_cost"][ctrl_i]))

    if n_acc == 0:
        print("  Aucun scénario traité — cost analysis échouée")
        return {}

    # Moyennes
    bus_attn_mean  = bus_attn_acc  / n_acc
    cost_mean      = cost_contr_acc / n_acc
    mc_mean        = mc_acc        / n_acc
    p_util_mean    = p_util_acc    / n_acc
    gen_p_mean     = gen_p_acc     / n_acc
    ctrl_idx       = np.where(ctrl_mask)[0]

    r_cost_mean = float(np.mean(r_cost_list)) if r_cost_list else 0.0
    r_mc_mean   = float(np.mean(r_mc_list))   if r_mc_list   else 0.0
    print(f"  Pearson r(attn, cost_contribution) = {r_cost_mean:+.3f}")
    print(f"  Pearson r(attn, marginal_cost)     = {r_mc_mean:+.3f}")

    # Top-10 bus par coût
    top10_cost = ctrl_idx[np.argsort(cost_mean[ctrl_idx])[::-1][:10]].tolist()
    top10_attn = ctrl_idx[np.argsort(bus_attn_mean[ctrl_idx])[::-1][:10]].tolist()
    print(f"  Top-10 bus par coût      : {[b+1 for b in top10_cost]}")
    print(f"  Top-10 bus par attention : {[b+1 for b in top10_attn]}")

    summary = {
        "model": "gridfm", "n_scenarios": n_acc,
        "pearson_attn_cost": r_cost_mean,
        "pearson_attn_marginal_cost": r_mc_mean,
        "top10_bus_by_cost": [int(b) + 1 for b in top10_cost],
        "top10_bus_by_attn": [int(b) + 1 for b in top10_attn],
    }
    out_dir.joinpath("cost_xai_summary.json").write_text(json.dumps(summary, indent=2))

    # Scatter : attention vs cost contribution
    attn_c = bus_attn_mean[ctrl_idx]
    cost_c = cost_mean[ctrl_idx]
    mc_c   = mc_mean[ctrl_idx]
    util_c = p_util_mean[ctrl_idx]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    sc = ax.scatter(cost_c, attn_c, c=mc_c, cmap="plasma", s=60, alpha=0.8)
    plt.colorbar(sc, ax=ax, label="Coût marginal moyen")
    ax.set_xlabel("Contribution coût moyenne (c1·Pg + c2·Pg²)")
    ax.set_ylabel("Attention normalisée moyenne")
    r_ = _pearson(cost_c, attn_c)
    ax.set_title(f"Attention vs dispatch cost  (r={r_:+.3f})")
    top5 = np.argsort(cost_c)[-5:]
    for i in top5:
        ax.annotate(f"bus {ctrl_idx[i]+1}", (cost_c[i], attn_c[i]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")

    ax = axes[1]
    order = np.argsort(mc_c)
    bars = ax.bar(range(len(order)), mc_c[order], color="steelblue", alpha=0.6,
                  label="Coût marginal")
    ax2 = ax.twinx()
    ax2.plot(range(len(order)), attn_c[order], "o-", color="#E07B39", ms=4,
             label="Attention")
    ax.set_xlabel("Générateurs triés par coût marginal (merit order)")
    ax.set_ylabel("Coût marginal moyen", color="steelblue")
    ax2.set_ylabel("Attention normalisée", color="#E07B39")
    ax.set_title("Merit order vs attention — GridFM")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"b{ctrl_idx[order[i]]+1}" for i in range(len(order))],
                       rotation=90, fontsize=6)
    plt.tight_layout()
    fig.savefig(out_dir / "cost_analysis.png", dpi=150)
    plt.close()

    # Cost reduction map : MC vs P-headroom, taille = attention
    headroom = (1.0 - util_c).clip(0, 1)
    fig, ax = plt.subplots(figsize=(7, 5))
    sizes = (attn_c / (attn_c.max() + 1e-12)) * 400 + 20
    sc = ax.scatter(headroom, mc_c, s=sizes, c=util_c, cmap="RdYlGn_r",
                    alpha=0.8, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="P utilisation")
    ax.set_xlabel("P headroom (1 - Pg/Pg_max)")
    ax.set_ylabel("Coût marginal moyen")
    ax.set_title("Cost reduction map — GridFM  (taille ∝ attention)")
    top3 = np.argsort(mc_c)[-3:]
    for i in top3:
        ax.annotate(f"bus {ctrl_idx[i]+1}", (headroom[i], mc_c[i]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    plt.tight_layout()
    fig.savefig(out_dir / "cost_reduction_map.png", dpi=150)
    plt.close()

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 5. Visualisation réseau : 6 scénarios clés avec attention overlay
# ─────────────────────────────────────────────────────────────────────────────

def select_key_scenarios(loader, max_scan=500):
    """Sélectionne 6 scénarios représentatifs (peak, low, high_cost, easy, congestion, slack)."""
    from opf_task import opf_decision_space
    records = []  # (idx, batch, total_load, opt_cost, load_std)
    for i, batch in enumerate(loader):
        if i >= max_scan:
            break
        bd = {k: v for k, v in batch.items() if k != "hetero"}
        # Total load = -Re(S_start)  (convention OPFData: injections)
        S = bd.get("S_start")
        if S is None:
            continue
        s_np = S.squeeze(0).numpy()
        total_load = float(-s_np.real.sum())
        load_std   = float(s_np.real.std())
        # Coût optimal (depuis batch si disponible)
        opt_cost = 0.0
        if "Gen_cost_total" in bd:
            opt_cost = float(bd["Gen_cost_total"].item())
        records.append((i, batch, total_load, opt_cost, load_std))

    if not records:
        return {}

    idx_total = np.array([r[2] for r in records])
    idx_cost  = np.array([r[3] for r in records])
    idx_std   = np.array([r[4] for r in records])

    scenarios = {}
    scenarios["peak_load"]   = records[int(np.argmax(idx_total))]
    scenarios["low_load"]    = records[int(np.argmin(idx_total))]
    scenarios["high_cost"]   = records[int(np.argmax(idx_cost))] if idx_cost.sum() > 0 else records[int(np.argmax(idx_total))]
    scenarios["easy"]        = records[int(np.argmin(idx_cost))] if idx_cost.sum() > 0 else records[int(np.argmin(idx_total))]
    scenarios["congestion"]  = records[int(np.argmax(idx_std))]
    # slack_heavy : scénario avec load_std maximale (différent de congestion si possible)
    std_order = np.argsort(idx_std)[::-1]
    scenarios["slack_heavy"] = records[int(std_order[1])] if len(std_order) > 1 else records[int(std_order[0])]

    return scenarios


def visualize_network_attention(model, batch, device, out_dir, label,
                                topo, f_buses, t_buses):
    """Carte réseau case118 colorée par attention GridFM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        attn_bus, _, _, _, n_nodes, c1_bus, V_pred, _, _, _, ei_bb = \
            extract_gridfm_attention(model, batch, device)
    except Exception as e:
        print(f"  visualisation {label}: erreur: {e}")
        return

    # Graphe NetworkX
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for fi, ti in zip(f_buses, t_buses):
        G.add_edge(int(fi), int(ti))

    # Layout
    try:
        pos = nx.kamada_kawai_layout(G)
    except Exception:
        pos = nx.spring_layout(G, seed=42)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bus type pour couleur des nœuds
    bd = {k: v for k, v in batch.items() if k != "hetero"}
    bus_type = bd["bus_type"].squeeze(0).cpu().numpy().astype(int)
    gen_buses = set(np.where(c1_bus > 0)[0].tolist())
    slack_buses = set(np.where(bus_type == 3)[0].tolist())

    # Normalise attention pour la taille des nœuds
    attn_norm = attn_bus / (attn_bus.max() + 1e-12)
    node_size = (attn_norm * 500 + 50).tolist()
    node_color = ["#E07B39" if i in slack_buses else
                  "#3A9E6A" if i in gen_buses else
                  "#2E6BAD" for i in range(n_nodes)]

    # Subplot 1 : attention overlay
    ax = axes[0]
    # Dessiner arêtes avec largeur proportionnelle à l'attention par bus
    for fi, ti in zip(f_buses, t_buses):
        edge_attn = (attn_norm[fi] + attn_norm[ti]) / 2
        ax.plot([pos[fi][0], pos[ti][0]], [pos[fi][1], pos[ti][1]],
                color=plt.cm.Blues(0.3 + 0.6 * edge_attn),
                lw=0.5 + 2 * edge_attn, alpha=0.7, zorder=1)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_size,
                           node_color=node_color, alpha=0.9, zorder=2)
    ax.set_title(f"GridFM — Attention overlay\n{label}")
    ax.axis("off")

    # Légende
    from matplotlib.patches import Patch
    legend_elem = [Patch(color="#E07B39", label="Slack bus"),
                   Patch(color="#3A9E6A", label="Générateur"),
                   Patch(color="#2E6BAD", label="Bus de charge")]
    ax.legend(handles=legend_elem, loc="lower right", fontsize=8)

    # Subplot 2 : voltage magnitude prédit
    vm = V_pred[:, 0]
    vm_norm = (vm - vm.min()) / (vm.max() - vm.min() + 1e-6)
    node_color_vm = [plt.cm.RdYlGn(v) for v in vm_norm]
    node_size_v = [60] * n_nodes

    for fi, ti in zip(f_buses, t_buses):
        ax = axes[1]
        ax.plot([pos[fi][0], pos[ti][0]], [pos[fi][1], pos[ti][1]],
                "k-", lw=0.4, alpha=0.3, zorder=1)

    ax = axes[1]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_size_v,
                           node_color=node_color_vm, alpha=0.9, zorder=2)
    ax.set_title(f"GridFM — Tension prédite (V_mag)\n{label}")
    ax.axis("off")

    plt.suptitle(f"GridFM XAI — {label}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fname = out_dir / f"network_attention_{label}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {fname}")


def run_visualization(model, loader, device, out_dir, topo, f_buses, t_buses,
                      n_scan=300):
    print("\n--- 5/5 : Network visualisation (6 scénarios clés) ---")
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = select_key_scenarios(loader, max_scan=n_scan)
    if not scenarios:
        print("  Aucun scénario sélectionné — visualization skipped")
        return

    for label, (_, batch, total_load, opt_cost, _) in scenarios.items():
        print(f"  Scénario {label} (load={total_load:.1f} pu, cost={opt_cost:.1f})")
        visualize_network_attention(
            model, batch, device, out_dir, label, topo, f_buses, t_buses)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="GridFM XAI complet (topologie+LMP+têtes+coût+viz)")
    p.add_argument("--ckpt",         required=True)
    p.add_argument("--opfdata_root", required=True)
    p.add_argument("--case_name",    default="pglib_opf_case118_ieee")
    p.add_argument("--n_scenarios",  type=int, default=100)
    p.add_argument("--out_dir",      required=True)
    args = p.parse_args()

    out = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== GridFM XAI Analysis — complet ===")
    print(f"  Checkpoint : {args.ckpt}")
    print(f"  Case       : {args.case_name}")
    print(f"  Scénarios  : {args.n_scenarios}")
    print(f"  Device     : {device}")

    model, n_heads, n_layers = load_gridfm(args.ckpt)
    model.to(device)

    # Monkey-patch tous les TransformerConv bus-bus pour capturer _alpha
    # (HeteroConv ne passe jamais return_attention_weights=True)
    patched = patch_gridfm_for_attention(model)
    print(f"  Patched {len(patched)} bus-bus TransformerConv layers")

    from opfdata_pipeline import make_opfdata_loaders
    _, _, _, loader = make_opfdata_loaders(
        args.opfdata_root, args.case_name,
        batch_size=1, max_train=1, max_valid=1,
        max_test=max(args.n_scenarios + 50, 500),
        num_workers=0,
    )

    # 1. Topologie (construit aussi topo + bus_type pour la suite)
    topo_summary, topo, bus_type_arr = run_topology_analysis(
        model, loader, device, out / "topology", args.n_scenarios)

    # 2. LMP
    rho_lmp_all, rho_lmp_gen = run_lmp_analysis(
        model, loader, device, out / "lmp", args.n_scenarios)

    # 3. Head specialization
    head_summary = run_head_specialization(
        model, loader, device, out / "heads", n_heads, topo,
        n_scenarios=min(50, args.n_scenarios))

    # 4. Coût driver
    cost_summary = run_cost_analysis(
        model, loader, device, out / "cost", args.n_scenarios)

    # 5. Visualisation
    # Récupérer f_buses/t_buses depuis le premier batch disponible
    f_buses, t_buses = [], []
    for batch in loader:
        try:
            _, _, f_br, t_br, _, _, _, _, _, _, _ = \
                extract_gridfm_attention(model, batch, device)
            f_buses, t_buses = f_br, t_br
            break
        except Exception:
            continue

    if f_buses:
        run_visualization(model, loader, device, out / "viz", topo,
                          f_buses, t_buses, n_scan=min(300, args.n_scenarios + 100))

    # Résumé global
    deg = topo_summary.get("degree")
    global_summary = {
        "model":        "gridfm",
        "checkpoint":   str(args.ckpt),
        "case":         args.case_name,
        "n_scenarios":  args.n_scenarios,
        "n_heads":      n_heads,
        "n_layers":     n_layers,
        "topology":     topo_summary,
        "lmp_spearman": rho_lmp_all,
        "lmp_spearman_gen": rho_lmp_gen,
        "head_specialization": {k: v.get("degree") for k, v in head_summary.items()},
        "cost_analysis": cost_summary,
    }
    out.joinpath("gridfm_xai_global_summary.json").write_text(
        json.dumps(global_summary, indent=2))

    # Restaurer les forwards originaux
    restore_gridfm_patches(model)

    def _fmt(v): return f"{v:+.4f}" if isinstance(v, float) and not (v != v) else str(v)
    print(f"\n=== GridFM XAI terminé ===")
    print(f"  ρ_degree = {_fmt(deg)}  (PIGNN: -0.771)")
    print(f"  ρ_LMP    = {_fmt(rho_lmp_all)}  (PIGNN: -0.210)")
    print(f"  Résultats : {out}")


if __name__ == "__main__":
    main()
