"""
exps/eval_gnn_metrics.py
========================
Evalúa métricas de regresión (MSE, RMSE, MAE) y correlaciones de rango de Spearman
(ρ(GNN, IC), ρ(IC, SIS), ρ(GNN, SIS)) del modelo GNN universal ('modelo_gnn.pth')
por grafo (split 80/20) y en modo zero-shot sobre Twitch Francia.
"""

import os
import sys
import glob
import torch
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from entrenamiento_gnn import create_data_object, GNNRegresor
from graph_utils import prepare_graph
from phase1_celf import ic_model_spread
from phase2_sis import compute_sustained_influence

GT_DIR = os.path.join(REPO_ROOT, 'exps', 'ground_truth')

device = torch.device('cpu')
model = GNNRegresor(in_channels=3, hidden_channels=32).to(device)
model.load_state_dict(torch.load('modelo_gnn.pth', map_location=device))
model.eval()

csv_files = sorted(glob.glob(os.path.join(GT_DIR, 'dataset_*.csv')))
df_list = [pd.read_csv(f) for f in csv_files]
df = pd.concat(df_list, ignore_index=True)

print("=== 1. MÉTRICAS DE VALIDACIÓN DE LA GNN POR GRAFO (80/20 SPLIT, SEED=42) ===")
for d_name in ['facebook_combined.txt', 'Wiki-Vote.txt', 'musae_PTBR_edges.csv', 'deezer_europe_edges.csv', 'Email-Enron.txt']:
    filepath = os.path.join('datasets', d_name)
    if not os.path.exists(filepath):
        continue
    df_sub = df[df['dataset_name'] == d_name]
    data = create_data_object(filepath, df_sub)
    with torch.no_grad():
        pred = model(data.x, data.edge_index).numpy()
    y_true = data.y.numpy()
    tr = data.train_mask.numpy()
    te = data.test_mask.numpy()
    all_m = tr | te

    train_mse = np.mean((pred[tr] - y_true[tr]) ** 2)
    test_mse = np.mean((pred[te] - y_true[te]) ** 2)
    test_rmse = np.sqrt(test_mse)
    test_mae = np.mean(np.abs(pred[te] - y_true[te]))
    rho_te, _ = spearmanr(pred[te], y_true[te])
    rho_all, _ = spearmanr(pred[all_m], y_true[all_m])

    G = prepare_graph(filepath, escala_costos=12.0, seed=42)
    nodos_lista = list(G.nodes())
    te_indices = np.where(te)[0]
    sis_te = [compute_sustained_influence(G, [nodos_lista[i]], T=8, beta=0.02, delta=0.10, mc_simulations=15) for i in te_indices]
    rho_gnn_sis, _ = spearmanr(pred[te], sis_te)
    rho_ic_sis, _ = spearmanr(y_true[te], sis_te)

    print(f"{d_name:24s} | N={all_m.sum():3d} (Tr={tr.sum():3d}, Te={te.sum():2d}) | "
          f"Tr_MSE={train_mse:8.1f} | Te_MSE={test_mse:8.1f} | Te_RMSE={test_rmse:5.2f} | "
          f"Te_MAE={test_mae:5.2f} | ρ(GNN,IC_Te)={rho_te:.4f} | ρ(GNN,IC_All)={rho_all:.4f} | "
          f"ρ(IC,SIS)={rho_ic_sis:.4f} | ρ(GNN,SIS)={rho_gnn_sis:.4f}")

print("\n=== 2. ZERO-SHOT TWITCH FRANCIA ===")
G_fr = prepare_graph('datasets/twitch/FR/musae_FR_edges.csv', escala_costos=12.0, seed=42)
nodos_fr = list(G_fr.nodes())
node_to_idx = {n: i for i, n in enumerate(nodos_fr)}
pr_fr = nx.pagerank(G_fr)
x_fr = torch.zeros((len(nodos_fr), 3), dtype=torch.float)
for n in nodos_fr:
    idx = node_to_idx[n]
    x_fr[idx, 0] = G_fr.degree(n)
    x_fr[idx, 1] = G_fr.nodes[n]['cost']
    x_fr[idx, 2] = pr_fr[n]
x_fr = (x_fr - x_fr.mean(dim=0)) / (x_fr.std(dim=0) + 1e-8)
edges_fr = list(G_fr.edges())
edge_index_fr = torch.tensor([[node_to_idx[u], node_to_idx[v]] for u, v in edges_fr], dtype=torch.long).t().contiguous()
with torch.no_grad():
    pred_fr = model(x_fr, edge_index_fr).numpy()

sorted_fr = sorted(nodos_fr, key=lambda u: G_fr.degree(u), reverse=True)
sample_fr = [sorted_fr[i] for i in np.linspace(0, len(sorted_fr) - 1, 40, dtype=int)]
gnn_v = [pred_fr[node_to_idx[u]] for u in sample_fr]
ic_v = [ic_model_spread(G_fr, [u], mc_simulations=10) for u in sample_fr]
sis_v = [compute_sustained_influence(G_fr, [u], T=8, beta=0.02, delta=0.10, mc_simulations=15) for u in sample_fr]
print(f"Twitch FR Zero-Shot (n=40) | ρ(GNN, IC)={spearmanr(gnn_v, ic_v)[0]:.4f} | "
      f"ρ(IC, SIS)={spearmanr(ic_v, sis_v)[0]:.4f} | ρ(GNN, SIS)={spearmanr(gnn_v, sis_v)[0]:.4f}")
