"""
exps/run_benchmark_part1.py
===========================
Experimentos adicionales — Parte 1 (5 semillas, Zero-Leakage Out-of-Domain).
Compara en 4 redes no vistas (Facebook SNAP, Wiki-Vote, Twitch Francia, Email-Enron):
  - Dos-Fases GNN-Strict (k'=20)
  - Filtro Top-20 Grado + SIS
  - Filtro Top-20 PageRank + SIS
  - GLIE-Spread (selección neuronal directa)
  - GLIE-Ratio (selección neuronal directa por σ̂/c)
  - CELF/TBCELF Presupuestado (modelo IC)

Guarda la salida completa en 'results/logs/resultados_experimentos_adicionales_parte1.txt'.
"""

import os
import sys
import io
import time
import heapq
import torch
import numpy as np
import networkx as nx

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from graph_utils import prepare_graph
from entrenamiento_gnn import GNNRegresor
from phase2_sis import phase2_sis_dynamic, compute_sustained_influence

STRICT_MODEL_PATH = os.path.join(REPO_ROOT, 'modelo_gnn_strict.pth')
LOGS_DIR = os.path.join(REPO_ROOT, 'results', 'logs')
os.makedirs(LOGS_DIR, exist_ok=True)
OUT_FILE = os.path.join(LOGS_DIR, 'resultados_experimentos_adicionales_parte1.txt')

SEEDS = [42, 100, 2024, 7, 999]
B = 50.0
D = 8
K_PRIME = 20
BETA = 0.02
DELTA = 0.10
MC_FASE2 = 10
MC_CELF = 10
T_HORIZONTE = 20
MC_INF = 30

HELD_OUT_DATASETS = [
    ('Facebook SNAP', 'datasets/facebook_combined.txt', True),
    ('Wiki-Vote SNAP', 'datasets/Wiki-Vote.txt', True),
    ('Twitch Francia', 'datasets/twitch/FR/musae_FR_edges.csv', True),
    ('Email-Enron', 'datasets/Email-Enron.txt', False),
]


def gnn_predict_all(G, model_path):
    t0 = time.perf_counter()
    nodos = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodos)}
    pr = nx.pagerank(G)
    x = torch.zeros((len(nodos), 3), dtype=torch.float)
    for n in nodos:
        idx = node_to_idx[n]
        x[idx, 0] = G.degree(n)
        x[idx, 1] = G.nodes[n]['cost']
        x[idx, 2] = pr[n]
    x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-8)
    edges = list(G.edges())
    edge_index = torch.tensor([[node_to_idx[u], node_to_idx[v]] for u, v in edges], dtype=torch.long).t().contiguous()

    model = GNNRegresor(in_channels=3, hidden_channels=32)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    with torch.no_grad():
        preds = model(x, edge_index).numpy()
    t1 = time.perf_counter()
    pred_dict = {nodos[i]: float(preds[i]) for i in range(len(nodos))}
    return pred_dict, pr, (t1 - t0)


def select_glie_direct(G, pred_dict, total_budget, time_limit, mode='spread'):
    t0 = time.perf_counter()
    nodos = list(G.nodes())
    if mode == 'ratio':
        ranked = sorted(nodos, key=lambda u: pred_dict[u] / G.nodes[u]['cost'], reverse=True)
    else:
        ranked = sorted(nodos, key=lambda u: pred_dict[u], reverse=True)
    seeds = []
    rem_b = total_budget
    for u in ranked:
        if len(seeds) >= time_limit:
            break
        c = G.nodes[u]['cost']
        if c <= rem_b:
            seeds.append(u)
            rem_b -= c
    return seeds, (time.perf_counter() - t0)


def build_ic_csr(G):
    nodos = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodos)}
    A = nx.adjacency_matrix(G, nodelist=nodos, weight='weight').tocsr()
    return nodos, node_to_idx, A.indptr, A.indices, A.data


def ic_spread_csr(indptr, indices, data, seed_indices, N, mc_simulations=10):
    total = 0
    for _ in range(mc_simulations):
        active = np.zeros(N, dtype=np.bool_)
        active[seed_indices] = True
        frontier = list(seed_indices)
        count = len(seed_indices)
        while frontier:
            next_frontier = []
            for u in frontier:
                s = indptr[u]
                e = indptr[u + 1]
                if s == e:
                    continue
                nbrs = indices[s:e]
                probs = data[s:e]
                inactive_mask = ~active[nbrs]
                if not inactive_mask.any():
                    continue
                cand_nbrs = nbrs[inactive_mask]
                cand_probs = probs[inactive_mask]
                hits = cand_nbrs[np.random.rand(len(cand_nbrs)) < cand_probs]
                if len(hits) > 0:
                    active[hits] = True
                    count += len(hits)
                    next_frontier.extend(hits.tolist())
            frontier = next_frontier
        total += count
    return total / mc_simulations


def select_celf_budget_ic(G, total_budget, time_limit, mc_simulations=10):
    """
    Algoritmo CELF / TBCELF presupuestado bajo modelo IC (Weighted Cascade) con CSR rápido:
    maximiza la razón beneficio-costo marginal Δ_IC(u | S) / c(u) usando evaluación perezosa (heapq),
    sujeto a ∑ c(u) <= B y |S| <= D.
    """
    t0 = time.perf_counter()
    nodos, node_to_idx, indptr, indices, data = build_ic_csr(G)
    N = len(nodos)
    costs = [G.nodes[u]['cost'] for u in nodos]

    Q = []  # min-heap: (-ratio, -gain, iter_eval, idx)
    ic_evals = 0
    for i in range(N):
        c = costs[i]
        if c <= total_budget:
            if indptr[i] == indptr[i + 1]:
                g = 1.0
            else:
                g = ic_spread_csr(indptr, indices, data, [i], N, mc_simulations=mc_simulations)
            ic_evals += 1
            heapq.heappush(Q, (-(g / c), -g, 0, i))

    seed_idxs = []
    current_spread = 0.0
    rem_b = total_budget

    for r in range(time_limit):
        chosen = None
        while Q:
            neg_ratio, neg_gain, last_iter, i = heapq.heappop(Q)
            c = costs[i]
            if c > rem_b:
                continue
            if last_iter == r or r == 0:
                chosen = (i, -neg_gain, c)
                break
            else:
                new_spread = ic_spread_csr(indptr, indices, data, seed_idxs + [i], N, mc_simulations=mc_simulations)
                ic_evals += 1
                marg_gain = max(0.0, new_spread - current_spread)
                new_ratio = marg_gain / c
                if not Q or new_ratio >= -Q[0][0]:
                    chosen = (i, marg_gain, c)
                    break
                else:
                    heapq.heappush(Q, (-new_ratio, -marg_gain, r, i))
        if chosen is None:
            break
        i_best, g_best, c_best = chosen
        seed_idxs.append(i_best)
        current_spread += g_best
        rem_b -= c_best

    seeds = [nodos[i] for i in seed_idxs]
    return seeds, ic_evals, (time.perf_counter() - t0)


def fmt_stat(vals):
    arr = np.array(vals, dtype=float)
    mean = arr.mean()
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, std, ci95


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()


if __name__ == '__main__':
    with open(OUT_FILE, 'w', encoding='utf-8') as f_out:
        orig_stdout = sys.stdout
        sys.stdout = Tee(orig_stdout, f_out)
        try:
            print("=" * 85)
            print("  EXPERIMENTOS ADICIONALES — PARTE 1 (5 SEMILLAS, ZERO-LEAKAGE OUT-OF-DOMAIN)")
            print(f"  Semillas: {SEEDS} | B={B}, D={D}, k'={K_PRIME}, β={BETA}, δ={DELTA}, T={T_HORIZONTE}")
            print("=" * 85)

            for ds_name, ds_path, run_celf in HELD_OUT_DATASETS:
                print(f"\n{'#'*85}\n  GRAFO NO VISTO (HELD-OUT): {ds_name} ({ds_path})\n{'#'*85}")
                G = prepare_graph(ds_path, escala_costos=12.0, seed=42)
                nodos = list(G.nodes())

                pred_dict, pr_dict, t_gnn_f1 = gnn_predict_all(G, STRICT_MODEL_PATH)
                cands_gnn = sorted(nodos, key=lambda u: pred_dict[u], reverse=True)[:K_PRIME]

                t0_deg = time.perf_counter()
                cands_deg = sorted(nodos, key=lambda u: G.degree(u), reverse=True)[:K_PRIME]
                t_deg_f1 = time.perf_counter() - t0_deg

                t0_pr = time.perf_counter()
                pr_only = nx.pagerank(G)
                cands_pr = sorted(nodos, key=lambda u: pr_only[u], reverse=True)[:K_PRIME]
                t_pr_f1 = time.perf_counter() - t0_pr

                methods = [
                    "Dos-Fases GNN-Strict (k'=20)",
                    'Filtro Top-20 Grado + SIS',
                    'Filtro Top-20 PageRank + SIS',
                    'GLIE-Spread (GNN Directa)',
                    'GLIE-Ratio (GNN σ̂/c)',
                ]
                if run_celf:
                    methods.append('CELF/TBCELF Presupuestado (IC)')

                metrics = {m: {'is': [], 'cost': [], 'n_seeds': [], 'evals': [], 't_tot': []} for m in methods}

                for s in SEEDS:
                    # 1. Dos-Fases GNN-Strict + SIS
                    np.random.seed(s)
                    t2 = time.perf_counter()
                    seeds_gnn, evals_gnn = phase2_sis_dynamic(G, cands_gnn, B, D, BETA, DELTA, MC_FASE2, verbose=False)
                    t_f2_gnn = time.perf_counter() - t2
                    is_gnn = compute_sustained_influence(G, seeds_gnn, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                    c_gnn = sum(G.nodes[u]['cost'] for u in seeds_gnn)
                    m = "Dos-Fases GNN-Strict (k'=20)"
                    metrics[m]['is'].append(is_gnn); metrics[m]['cost'].append(c_gnn); metrics[m]['n_seeds'].append(len(seeds_gnn))
                    metrics[m]['evals'].append(evals_gnn); metrics[m]['t_tot'].append(t_gnn_f1 + t_f2_gnn)

                    # 2. Filtro Top-20 Grado + SIS
                    np.random.seed(s)
                    t2 = time.perf_counter()
                    seeds_deg, evals_deg = phase2_sis_dynamic(G, cands_deg, B, D, BETA, DELTA, MC_FASE2, verbose=False)
                    t_f2_deg = time.perf_counter() - t2
                    is_deg = compute_sustained_influence(G, seeds_deg, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                    c_deg = sum(G.nodes[u]['cost'] for u in seeds_deg)
                    m = 'Filtro Top-20 Grado + SIS'
                    metrics[m]['is'].append(is_deg); metrics[m]['cost'].append(c_deg); metrics[m]['n_seeds'].append(len(seeds_deg))
                    metrics[m]['evals'].append(evals_deg); metrics[m]['t_tot'].append(t_deg_f1 + t_f2_deg)

                    # 3. Filtro Top-20 PageRank + SIS
                    np.random.seed(s)
                    t2 = time.perf_counter()
                    seeds_pr, evals_pr = phase2_sis_dynamic(G, cands_pr, B, D, BETA, DELTA, MC_FASE2, verbose=False)
                    t_f2_pr = time.perf_counter() - t2
                    is_pr = compute_sustained_influence(G, seeds_pr, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                    c_pr = sum(G.nodes[u]['cost'] for u in seeds_pr)
                    m = 'Filtro Top-20 PageRank + SIS'
                    metrics[m]['is'].append(is_pr); metrics[m]['cost'].append(c_pr); metrics[m]['n_seeds'].append(len(seeds_pr))
                    metrics[m]['evals'].append(evals_pr); metrics[m]['t_tot'].append(t_pr_f1 + t_f2_pr)

                    # 4. GLIE-Spread (GNN Directa sin Fase 2)
                    np.random.seed(s)
                    seeds_gs, t_gs = select_glie_direct(G, pred_dict, B, D, mode='spread')
                    is_gs = compute_sustained_influence(G, seeds_gs, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                    c_gs = sum(G.nodes[u]['cost'] for u in seeds_gs)
                    m = 'GLIE-Spread (GNN Directa)'
                    metrics[m]['is'].append(is_gs); metrics[m]['cost'].append(c_gs); metrics[m]['n_seeds'].append(len(seeds_gs))
                    metrics[m]['evals'].append(0); metrics[m]['t_tot'].append(t_gnn_f1 + t_gs)

                    # 5. GLIE-Ratio (GNN Directa σ̂/c sin Fase 2)
                    np.random.seed(s)
                    seeds_gr, t_gr = select_glie_direct(G, pred_dict, B, D, mode='ratio')
                    is_gr = compute_sustained_influence(G, seeds_gr, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                    c_gr = sum(G.nodes[u]['cost'] for u in seeds_gr)
                    m = 'GLIE-Ratio (GNN σ̂/c)'
                    metrics[m]['is'].append(is_gr); metrics[m]['cost'].append(c_gr); metrics[m]['n_seeds'].append(len(seeds_gr))
                    metrics[m]['evals'].append(0); metrics[m]['t_tot'].append(t_gnn_f1 + t_gr)

                    # 6. CELF / TBCELF Presupuestado (IC)
                    if run_celf:
                        np.random.seed(s)
                        seeds_cf, evals_cf, t_cf = select_celf_budget_ic(G, B, D, mc_simulations=MC_CELF)
                        is_cf = compute_sustained_influence(G, seeds_cf, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                        c_cf = sum(G.nodes[u]['cost'] for u in seeds_cf)
                        m = 'CELF/TBCELF Presupuestado (IC)'
                        metrics[m]['is'].append(is_cf); metrics[m]['cost'].append(c_cf); metrics[m]['n_seeds'].append(len(seeds_cf))
                        metrics[m]['evals'].append(evals_cf); metrics[m]['t_tot'].append(t_cf)

                    print(f"  [Seed {s:4d}] GNN={is_gnn:7.1f} (c={c_gnn:2.0f}) | Deg={is_deg:7.1f} (c={c_deg:2.0f}) | "
                          f"PR={is_pr:7.1f} (c={c_pr:2.0f}) | GLIE-Sp={is_gs:7.1f} (c={c_gs:2.0f}) | "
                          f"GLIE-Rat={is_gr:7.1f} (c={c_gr:2.0f})" + (f" | CELF-IC={is_cf:7.1f} (c={c_cf:2.0f}, t={t_cf:.1f}s)" if run_celf else ""))

                print(f"\n  RESUMEN ESTADÍSTICO ({ds_name}, n={len(SEEDS)} semillas):")
                print(f"  {'Método':<32s} | {'IS(S) Media ± Std (IC95%)':<28s} | {'Costo / 50':<12s} | {'Evals':<10s} | {'Tiempo (s)':<14s}")
                print("  " + "-" * 106)
                for m in methods:
                    im, istd, ici = fmt_stat(metrics[m]['is'])
                    cm, cstd, _ = fmt_stat(metrics[m]['cost'])
                    em, _, _ = fmt_stat(metrics[m]['evals'])
                    tm, tstd, _ = fmt_stat(metrics[m]['t_tot'])
                    print(f"  {m:<32s} | {im:8.2f} ± {istd:6.2f} (±{ici:5.2f}) | {cm:5.1f} ± {cstd:4.1f} | {em:10.1f} | {tm:6.2f} ± {tstd:4.2f}")
        finally:
            sys.stdout = orig_stdout

    print(f"\n[OK] Resultados Parte 1 guardados en {OUT_FILE}")
