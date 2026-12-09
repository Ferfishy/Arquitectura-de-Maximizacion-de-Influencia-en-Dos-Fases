"""
exps/run_benchmark_part2.py
===========================
Experimentos adicionales — Parte 2:
  A. Análisis del ruido de Monte Carlo en el Baseline sin filtro (MC=10 vs MC=50)
     frente al filtro de exclusión c(u) > 1 y Dos-Fases GNN-Strict (3 semillas, |V|=500).
  B. Evaluación del filtro simple de exclusión c(u) > 1 en redes completas
     (Twitch Francia, Facebook SNAP, Wiki-Vote SNAP).

Guarda la salida completa en 'results/logs/resultados_experimentos_adicionales_parte2.txt'.
"""

import os
import sys
import io
import time
import torch
import numpy as np
import networkx as nx

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from graph_utils import prepare_graph, sample_connected_subgraph
from entrenamiento_gnn import GNNRegresor
from phase2_sis import phase2_sis_dynamic, compute_sustained_influence

STRICT_MODEL_PATH = os.path.join(REPO_ROOT, 'modelo_gnn_strict.pth')
LOGS_DIR = os.path.join(REPO_ROOT, 'results', 'logs')
os.makedirs(LOGS_DIR, exist_ok=True)
OUT_FILE = os.path.join(LOGS_DIR, 'resultados_experimentos_adicionales_parte2.txt')

SEEDS_3 = [42, 100, 2024]
B = 50.0
D = 8
BETA = 0.02
DELTA = 0.10
T_HORIZONTE = 20
MC_INF = 30


def fmt_stat(vals):
    arr = np.array(vals, dtype=float)
    mean = arr.mean()
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, std, ci95


def gnn_top_k(G, model_path, k_prime=20):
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
    top_k = [nodos[i] for i in np.argsort(preds)[::-1][:k_prime]]
    return top_k, (time.perf_counter() - t0)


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
            print("=" * 88)
            print("  EXPERIMENTOS ADICIONALES — PARTE 2: EXCLUSIÓN c(u)>1 Y BASELINE MC=10 vs MC=50")
            print("=" * 88)

            print("\n=== A. BASELINE SIN FILTRO (MC=10 vs MC=50) vs c(u)>1 vs GNN-STRICT (3 SEMILLAS, |V|=500) ===")
            for ds_name, ds_path in [
                ('Facebook SNAP', 'datasets/facebook_combined.txt'),
                ('Wiki-Vote SNAP', 'datasets/Wiki-Vote.txt'),
                ('Twitch Francia', 'datasets/twitch/FR/musae_FR_edges.csv'),
            ]:
                G_full = prepare_graph(ds_path, escala_costos=12.0, seed=42)
                G_sub = sample_connected_subgraph(G_full, 500, seed=42)
                nodos_sub = list(G_sub.nodes())
                cands_gt1 = [u for u in nodos_sub if G_sub.nodes[u]['cost'] > 1]
                cands_gnn, t_f1 = gnn_top_k(G_sub, STRICT_MODEL_PATH, k_prime=20)
                print(f"\n[{ds_name} | Subgrafo conexo |V|={G_sub.number_of_nodes()}, |E|={G_sub.number_of_edges():,}, c(u)>1={len(cands_gt1)}]")

                for label_m, cands_m, mc_val, tf1_m in [
                    ('Baseline Sin Filtro (MC=10)', nodos_sub, 10, 0.0),
                    ('Baseline Sin Filtro (MC=50)', nodos_sub, 50, 0.0),
                    ('Filtro Exclusión c(u)>1 (MC=10)', cands_gt1, 10, 0.0),
                    ("Dos-Fases GNN-Strict (k'=20, MC=10)", cands_gnn, 10, t_f1),
                ]:
                    is_l, c_l, ev_l, t_l, pct_c1_l = [], [], [], [], []
                    for s in SEEDS_3:
                        np.random.seed(s)
                        t0 = time.perf_counter()
                        seeds, evals = phase2_sis_dynamic(G_sub, cands_m, B, D, BETA, DELTA, mc_simulations=mc_val, verbose=False)
                        t_run = tf1_m + (time.perf_counter() - t0)
                        is_val = compute_sustained_influence(G_sub, seeds, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                        cost = sum(G_sub.nodes[u]['cost'] for u in seeds)
                        pct_c1 = 100.0 * sum(1 for u in seeds if G_sub.nodes[u]['cost'] == 1) / max(1, len(seeds))
                        is_l.append(is_val); c_l.append(cost); ev_l.append(evals); t_l.append(t_run); pct_c1_l.append(pct_c1)
                    im, istd, ici = fmt_stat(is_l)
                    cm, cstd, _ = fmt_stat(c_l)
                    em, _, _ = fmt_stat(ev_l)
                    tm, tstd, _ = fmt_stat(t_l)
                    p1m, _, _ = fmt_stat(pct_c1_l)
                    print(f"  {label_m:<36s} | IS(S)={im:7.2f} ± {istd:5.2f} (±{ici:5.2f}) | Costo={cm:4.1f}/50 | "
                          f"%Sem c=1: {p1m:5.1f}% | Evals={em:6.0f} | Tiempo={tm:6.1f}±{tstd:4.1f}s")

            print("\n\n=== B. FILTRO SIMPLE: EXCLUSIÓN DE NODOS COSTO 1 (c(u) > 1) EN REDES COMPLETAS ===")
            for ds_name, ds_path, seeds_use in [
                ('Twitch Francia', 'datasets/twitch/FR/musae_FR_edges.csv', SEEDS_3),
                ('Facebook SNAP', 'datasets/facebook_combined.txt', [42]),
                ('Wiki-Vote SNAP', 'datasets/Wiki-Vote.txt', [42]),
            ]:
                G = prepare_graph(ds_path, escala_costos=12.0, seed=42)
                cands_gt1 = [u for u in G.nodes() if G.nodes[u]['cost'] > 1]
                print(f"\n[{ds_name}] |V|={G.number_of_nodes():,} | Candidatos c(u)>1: {len(cands_gt1):,} ({100*len(cands_gt1)/G.number_of_nodes():.1f}%)")
                is_list, c_list, ev_list, t_list = [], [], [], []
                for s in seeds_use:
                    np.random.seed(s)
                    t0 = time.perf_counter()
                    seeds, evals = phase2_sis_dynamic(G, cands_gt1, B, D, BETA, DELTA, mc_simulations=10, verbose=False)
                    t_run = time.perf_counter() - t0
                    is_val = compute_sustained_influence(G, seeds, T=T_HORIZONTE, beta=BETA, delta=DELTA, mc_simulations=MC_INF)
                    cost = sum(G.nodes[u]['cost'] for u in seeds)
                    is_list.append(is_val); c_list.append(cost); ev_list.append(evals); t_list.append(t_run)
                    print(f"  [Seed {s:4d}] IS(S)={is_val:7.2f} | Costo={cost:4.1f}/50 | Semillas={len(seeds)} | Evals={evals:5d} | Tiempo={t_run:6.1f}s")
                im, istd, ici = fmt_stat(is_list)
                cm, cstd, _ = fmt_stat(c_list)
                em, _, _ = fmt_stat(ev_list)
                tm, tstd, _ = fmt_stat(t_list)
                print(f"  >> RESUMEN c(u)>1 ({ds_name}, n={len(seeds_use)}): IS(S)={im:.2f} ± {istd:.2f} | Costo={cm:.1f}±{cstd:.1f} | Evals={em:.0f} | Tiempo={tm:.1f}±{tstd:.1f}s")
        finally:
            sys.stdout = orig_stdout

    print(f"\n[OK] Resultados Parte 2 guardados en {OUT_FILE}")
