#!/usr/bin/env python3
"""
Vérifie si l'attention PIGNN encode la topologie du réseau plutôt que l'économie.

Hypothèse (from cross-model analysis): LMP Spearman ~ -0.21 (attention anti-corrélée
avec coûts marginaux). La question est: avec quoi l'attention est-elle positivement
corrélée?

Métriques calculées par bus:
  degree          — degré normalisé (topologique)
  betweenness     — centralité de chemin (topologique)
  closeness       — inverse de la distance moyenne (topologique)
  dist_to_slack   — distance BFS au bus slack (topologique, inverted)
  elec_influence  — Σ_l |PTDF[l,i]| (électrique, DC approx)
  diag_Zbus       — |Z_ii| de la matrice Zbus (électrique)

Pour chaque modèle × scénario clé:
  1. Calcule attention par bus (scatter depuis branches)
  2. Calcule toutes les métriques sur le graphe réseau
  3. Spearman ρ(attention, métrique) × chaque métrique

Output:
  topology_attention_summary.json  — tableau complet
  topology_heatmap.png             — ρ par modèle × métrique
  topology_scatter_{metric}.png    — scatter attention vs métrique

Usage:
  python analyze_topology_attention.py \
      --ckpts name:path ...  \
      --opfdata_root /path/opfdata \
      --case_name pglib_opf_case118_ieee \
      --out_dir results/xai/topology/case118 \
      --xai_key_dir results/xai/key_scenarios/case118
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
for _p in [str(_ROOT), str(_ROOT / "shared"), str(_ROOT / "models" / "pignn"),
           str(_ROOT / "models" / "pignn" / "xai")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from opfdata_pipeline import make_opfdata_loaders, GEN
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx


# ── topologie réseau ──────────────────────────────────────────────────────────
def build_topology_metrics(f_buses, t_buses, n_nodes, bus_type_arr,
                           Y_complex=None, edge_susceptances=None):
    """
    Calcule les métriques topologiques et électriques par bus.

    Returns dict of arrays of shape (n_nodes,).
    """
    # Graphe non orienté
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for fi, ti in zip(f_buses, t_buses):
        G.add_edge(int(fi), int(ti))

    # 1. Degré normalisé
    degree = np.array([G.degree(i) for i in range(n_nodes)], dtype=np.float32)
    degree_norm = degree / (degree.max() + 1e-12)

    # 2. Betweenness centrality
    bc = nx.betweenness_centrality(G, normalized=True)
    betweenness = np.array([bc.get(i, 0.0) for i in range(n_nodes)], dtype=np.float32)

    # 3. Closeness centrality
    cc = nx.closeness_centrality(G)
    closeness = np.array([cc.get(i, 0.0) for i in range(n_nodes)], dtype=np.float32)

    # 4. Distance BFS au slack (bus_type == 3)
    slack_buses = [i for i in range(n_nodes) if int(bus_type_arr[i]) == 3]
    slack = slack_buses[0] if slack_buses else 0
    lengths = nx.single_source_shortest_path_length(G, slack)
    dist_arr = np.array([lengths.get(i, n_nodes) for i in range(n_nodes)], dtype=np.float32)
    # Inverser: plus proche du slack → valeur haute
    max_d = dist_arr.max()
    dist_to_slack = (max_d - dist_arr) / (max_d + 1e-12)

    # 5. Influence électrique via PTDF (DC approx)
    elec_influence = np.zeros(n_nodes, dtype=np.float32)
    if Y_complex is not None and edge_susceptances is not None:
        try:
            # Bbus = -Im(Ybus) pour admittances shunt incluses
            Bbus = -Y_complex.imag.astype(np.float64)  # (N, N)
            # Supprimer la ligne/col du slack
            idx = [i for i in range(n_nodes) if i != slack]
            Bbus_red = Bbus[np.ix_(idx, idx)]
            try:
                Binv = np.linalg.inv(Bbus_red)
            except np.linalg.LinAlgError:
                Binv = np.linalg.pinv(Bbus_red)

            n_br = len(f_buses)
            # Matrice d'incidence dirigée × susceptance
            Bf = np.zeros((n_br, n_nodes), dtype=np.float64)
            for l, (fi, ti) in enumerate(zip(f_buses, t_buses)):
                b = float(edge_susceptances[l]) if edge_susceptances is not None else 1.0
                Bf[l, int(fi)] += b
                Bf[l, int(ti)] -= b

            Bf_red = Bf[:, idx]  # supprimer col slack
            PTDF = Bf_red @ Binv  # (n_br, N-1)

            elec_full = np.zeros(n_nodes, dtype=np.float32)
            for j_red, j_full in enumerate(idx):
                elec_full[j_full] = float(np.abs(PTDF[:, j_red]).sum())
            elec_influence = elec_full / (elec_full.max() + 1e-12)
        except Exception as exc:
            print(f"  PTDF computation failed: {exc}")

    # 6. |Zii| diagonal de Zbus (impédance équivalente — électriquement central = Zii faible)
    diag_Zbus = np.zeros(n_nodes, dtype=np.float32)
    if Y_complex is not None:
        try:
            Zbus = np.linalg.inv(Y_complex.astype(np.complex128))
            zii = np.abs(np.diag(Zbus)).astype(np.float32)
            # Inverser: Zii faible → central électriquement → valeur haute
            diag_Zbus = 1.0 / (zii + 1e-6)
            diag_Zbus = diag_Zbus / (diag_Zbus.max() + 1e-12)
        except Exception as exc:
            print(f"  Zbus computation failed: {exc}")

    return {
        "degree":         degree_norm,
        "betweenness":    betweenness,
        "closeness":      closeness,
        "dist_to_slack":  dist_to_slack,
        "elec_influence": elec_influence,
        "diag_Zbus":      diag_Zbus,
    }


# ── attention par arête → par bus ────────────────────────────────────────────
def edge_attn_to_bus(attn_edges, f_buses, t_buses, n_nodes):
    """Moyenne de l'attention des arêtes incidentes pour chaque bus."""
    attn_bus = np.zeros(n_nodes, dtype=np.float32)
    cnt = np.zeros(n_nodes, dtype=np.float32)
    for l, (fi, ti) in enumerate(zip(f_buses, t_buses)):
        attn_bus[int(fi)] += attn_edges[l]
        attn_bus[int(ti)] += attn_edges[l]
        cnt[int(fi)] += 1
        cnt[int(ti)] += 1
    cnt = np.maximum(cnt, 1)
    return attn_bus / cnt


# ── corrélation de Spearman ───────────────────────────────────────────────────
def spearman(a, b):
    rho, pval = spearmanr(a, b)
    return float(rho) if np.isfinite(rho) else 0.0


# ── main ──────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True,
                   help="name:path pairs")
    p.add_argument("--opfdata_root", required=True)
    p.add_argument("--case_name",    default="pglib_opf_case118_ieee")
    p.add_argument("--out_dir",      required=True)
    p.add_argument("--xai_key_dir",  required=True,
                   help="Dossier contenant les scenario_attentions.json par modèle")
    p.add_argument("--n_heads",      type=int, default=4)
    p.add_argument("--num_attn_layers", type=int, default=1)
    return p.parse_args()


def main():
    args = get_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xai_dir = Path(args.xai_key_dir)

    ckpt_map = {}
    for item in args.ckpts:
        name, path = item.split(":", 1)
        ckpt_map[name] = path

    print(f"=== Topology–Attention Correlation Analysis ===")
    print(f"Case: {args.case_name}")
    print(f"Models: {list(ckpt_map.keys())}")

    # ── 1. Charger un batch pour construire la topologie ─────────────────────
    print("\nLoading one batch for topology construction...")
    from analyze_attention_lmp import _load_model, get_attention_and_loading
    from train_valid_test_pignn_opf import branch_rows_from_opfdata
    from opf_task import opf_decision_space

    _, _, _, loader = make_opfdata_loaders(
        args.opfdata_root, args.case_name, batch_size=1,
        max_train=1, max_valid=1, max_test=1, num_workers=0)
    batch = next(iter(loader))

    device = torch.device("cpu")
    # Charger le premier modèle pour obtenir topologie
    first_name = list(ckpt_map.keys())[0]
    model_ref, _ = _load_model(ckpt_map[first_name],
                                n_heads=args.n_heads,
                                num_attn_layers=args.num_attn_layers)
    model_ref.eval()

    rec_ref = get_attention_and_loading(model_ref, batch, device)
    f_buses   = rec_ref["f_buses"]
    t_buses   = rec_ref["t_buses"]
    n_nodes   = rec_ref["n_nodes"]
    bus_type  = rec_ref["bus_type"]  # (N,) int

    # Récupérer Ybus et susceptances de branches
    bd = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
          for k, v in batch.items() if k != "hetero"}
    hb = batch["hetero"]
    br = branch_rows_from_opfdata(hb, device)

    Y_np = None
    try:
        Y_np = bd["Ybus"].numpy().squeeze()  # (N, N) complex
        if Y_np.ndim == 3:
            Y_np = Y_np[0]
    except Exception as e:
        print(f"  Ybus non disponible: {e}")

    # Susceptances des branches (imag part de y_series)
    edge_susc = None
    try:
        y_series = br["Branch_y_series_from"].squeeze(0).cpu().numpy()
        # y_series_from = g+jb; imaginary part = b (susceptance)
        if np.iscomplexobj(y_series):
            edge_susc = np.abs(y_series.imag)
        else:
            edge_susc = np.ones(len(f_buses))
    except Exception as e:
        print(f"  Branch susceptances non disponibles: {e}")

    # ── 2. Calculer métriques topologiques (une fois pour tout le réseau) ─────
    print("\nComputing topology metrics...")
    topo = build_topology_metrics(f_buses, t_buses, n_nodes, bus_type,
                                  Y_complex=Y_np, edge_susceptances=edge_susc)
    for m, arr in topo.items():
        print(f"  {m:<18}: mean={arr.mean():.3f}  std={arr.std():.3f}  "
              f"min={arr.min():.3f}  max={arr.max():.3f}")

    # ── 3. Charger attentions sauvegardées par xai_key ───────────────────────
    # Structure: xai_key_dir/{model_name}/scenario_attentions.json
    # Contient: {cat: [attn_edge_0, ..., attn_edge_L]} per cat
    print("\nLoading saved attentions from xai_key_dir...")

    METRICS = list(topo.keys())
    # results[model][cat][metric] = rho
    all_results = {}

    for model_name in ckpt_map:
        json_path = xai_dir / model_name / "scenario_attentions.json"
        if not json_path.exists():
            print(f"  {model_name}: scenario_attentions.json non trouvé — skip")
            continue

        attn_data = json.loads(json_path.read_text())
        all_results[model_name] = {}

        for cat, attn_list in attn_data.items():
            if attn_list is None:
                print(f"  {model_name}/{cat}: pas d'attention — skip")
                continue
            attn_edge = np.array(attn_list, dtype=np.float32)
            if len(attn_edge) != len(f_buses):
                print(f"  {model_name}/{cat}: longueur attention {len(attn_edge)} ≠ n_branches {len(f_buses)} — skip")
                continue

            attn_bus = edge_attn_to_bus(attn_edge, f_buses, t_buses, n_nodes)
            cat_rho = {}
            for m_name, m_arr in topo.items():
                cat_rho[m_name] = spearman(attn_bus, m_arr)
            all_results[model_name][cat] = {
                "rho": cat_rho,
                "attn_bus_top5": np.argsort(attn_bus)[::-1][:5].tolist(),
            }
            rho_str = "  ".join(f"{m}={cat_rho[m]:+.3f}" for m in METRICS)
            print(f"  {model_name}/{cat}: {rho_str}")

    # ── 4. Tableau récapitulatif ──────────────────────────────────────────────
    print("\n=== Spearman ρ(attention, métrique) — moyenne sur scénarios ===")
    # Moyenne des ρ sur tous les scénarios par modèle × métrique
    mean_rho = {}  # {model: {metric: mean_rho}}
    for mname, cat_dict in all_results.items():
        rho_per_metric = {m: [] for m in METRICS}
        for cat, cdata in cat_dict.items():
            for m in METRICS:
                rho_per_metric[m].append(cdata["rho"].get(m, 0.0))
        mean_rho[mname] = {m: float(np.mean(v)) if v else 0.0
                           for m, v in rho_per_metric.items()}

    # Affichage tableau
    print(f"{'Modèle':<16}", end="")
    for m in METRICS:
        print(f"  {m:<18}", end="")
    print()
    for mname, row in mean_rho.items():
        print(f"{mname:<16}", end="")
        for m in METRICS:
            v = row[m]
            print(f"  {v:+.3f}             ", end="")
        print()

    # ── 5. Identifier la métrique la plus corrélée ───────────────────────────
    print("\n=== Métrique la plus corrélée avec l'attention ===")
    all_means = {m: [] for m in METRICS}
    for mname, row in mean_rho.items():
        for m in METRICS:
            all_means[m].append(row[m])
    global_mean = {m: float(np.mean(v)) for m, v in all_means.items()}
    best_metric = max(global_mean, key=lambda m: abs(global_mean[m]))
    print(f"  → {best_metric}: ρ={global_mean[best_metric]:+.3f}")
    for m, v in sorted(global_mean.items(), key=lambda x: -abs(x[1])):
        print(f"    {m:<18}: {v:+.3f}")

    # ── 6. Sauvegarder résultats ──────────────────────────────────────────────
    summary = {
        "case_name":   args.case_name,
        "models":      list(ckpt_map.keys()),
        "metrics":     METRICS,
        "mean_rho_per_model": mean_rho,
        "global_mean_rho":    global_mean,
        "best_metric":        best_metric,
        "per_model_per_cat":  {
            mname: {
                cat: cdata["rho"]
                for cat, cdata in cat_dict.items()
            }
            for mname, cat_dict in all_results.items()
        },
    }
    out_json = out_dir / "topology_attention_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n→ Summary saved: {out_json}")

    # ── 7. Heatmap ρ(modèle, métrique) ──────────────────────────────────────
    if mean_rho:
        try:
            models_list  = list(mean_rho.keys())
            metrics_list = METRICS
            mat = np.array([[mean_rho[m][met] for met in metrics_list]
                            for m in models_list])  # (n_models, n_metrics)

            fig, ax = plt.subplots(figsize=(max(10, len(metrics_list) * 1.8),
                                            max(4, len(models_list) * 1.1)))
            im = ax.imshow(mat, cmap="RdBu", vmin=-0.5, vmax=0.5, aspect="auto")
            plt.colorbar(im, ax=ax, label="Spearman ρ")
            ax.set_xticks(range(len(metrics_list)))
            ax.set_xticklabels(metrics_list, rotation=35, ha="right", fontsize=9)
            ax.set_yticks(range(len(models_list)))
            ax.set_yticklabels(models_list, fontsize=9)
            ax.set_title(f"Corrélation attention–topologie — {args.case_name}",
                         fontsize=11, fontweight="bold")
            for i in range(len(models_list)):
                for j in range(len(metrics_list)):
                    ax.text(j, i, f"{mat[i,j]:+.2f}", ha="center", va="center",
                            fontsize=8, color="black")
            plt.tight_layout()
            hmap_path = out_dir / "topology_heatmap.png"
            plt.savefig(hmap_path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            print(f"→ Heatmap saved: {hmap_path}")
        except Exception as e:
            print(f"  Heatmap failed: {e}")

    # ── 8. Scatter attention vs meilleure métrique ───────────────────────────
    try:
        # Choisir un modèle et scénario représentatif
        rep_model = list(all_results.keys())[0] if all_results else None
        if rep_model:
            rep_cats = list(all_results[rep_model].keys())[:3]
            json_path = xai_dir / rep_model / "scenario_attentions.json"
            attn_data = json.loads(json_path.read_text())
            best_arr = topo[best_metric]

            fig, axes = plt.subplots(1, len(rep_cats), figsize=(5 * len(rep_cats), 5))
            if len(rep_cats) == 1:
                axes = [axes]
            for ax, cat in zip(axes, rep_cats):
                attn_list = attn_data.get(cat)
                if attn_list is None:
                    continue
                attn_bus = edge_attn_to_bus(np.array(attn_list), f_buses, t_buses, n_nodes)
                rho = spearman(attn_bus, best_arr)
                ax.scatter(best_arr, attn_bus, alpha=0.6, s=20, c="#2a6ebb")
                ax.set_xlabel(f"{best_metric} (norm)", fontsize=9)
                ax.set_ylabel("Attention par bus (norm)", fontsize=9)
                ax.set_title(f"{rep_model} | {cat}\nρ={rho:+.3f}", fontsize=9)
            fig.suptitle(f"Scatter: attention vs {best_metric}", fontsize=11, fontweight="bold")
            plt.tight_layout()
            sc_path = out_dir / f"scatter_attention_vs_{best_metric}.png"
            plt.savefig(sc_path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            print(f"→ Scatter saved: {sc_path}")
    except Exception as e:
        print(f"  Scatter failed: {e}")

    print(f"\n=== Topology analysis done → {out_dir} ===")


if __name__ == "__main__":
    main()
