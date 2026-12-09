"""
exps/train_strict_and_check.py
==============================
Entrena la GNN bajo partición estricta sin fuga de datos (Zero-Leakage Out-of-Domain):
  - Entrenamiento exclusivo: {Deezer Europe, soc-Epinions1, Slashdot0811}
  - Evaluación en 4 redes no vistas de familias disjuntas:
    {Facebook SNAP, Wiki-Vote SNAP, Twitch Francia, Email-Enron}

Guarda los pesos en 'modelo_gnn_strict.pth' en la raíz del repositorio y reporta
RMSE, MAE, correlaciones de rango de Spearman (ρ) y solapamiento Top-20.
"""

import os
import sys
import time
import torch
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from entrenamiento_gnn import create_data_object, GNNRegresor
from graph_utils import prepare_graph
from phase1_celf import ic_model_spread
from phase2_sis import compute_sustained_influence

GT_DIR = os.path.join(REPO_ROOT, 'exps', 'ground_truth')
STRICT_MODEL_PATH = os.path.join(REPO_ROOT, 'modelo_gnn_strict.pth')

torch.manual_seed(42)
np.random.seed(42)

TRAIN_SPECS = [
    ('deezer_europe_edges.csv', 'dataset_deezer_europe_edges.csv'),
    ('soc-Epinions1.txt', 'dataset_soc-Epinions1.csv'),
    ('Slashdot0811.txt', 'dataset_Slashdot0811.csv'),
]

print("=== 1. ENTRENANDO GNN ESTRICTA (ZERO-LEAKAGE) SOLO EN {Deezer, Epinions, Slashdot} ===")
t0 = time.perf_counter()
train_data_list = []
for d_name, csv_file in TRAIN_SPECS:
    df_sub = pd.read_csv(os.path.join(GT_DIR, csv_file))
    data_obj = create_data_object(os.path.join('datasets', d_name), df_sub)
    train_data_list.append(data_obj)

loader = DataLoader(train_data_list, batch_size=1, shuffle=True)
model = GNNRegresor(in_channels=3, hidden_channels=32)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.MSELoss()

for epoch in range(1, 201):
    model.train()
    tr_loss = 0.0
    te_loss = 0.0
    for data in loader:
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        tr_loss += loss.item()
        with torch.no_grad():
            model.eval()
            pred = model(data.x, data.edge_index)
            te_loss += criterion(pred[data.test_mask], data.y[data.test_mask]).item()
            model.train()
    if epoch in (1, 50, 100, 150, 200):
        print(f"  Época {epoch:03d}/200 | Train MSE: {tr_loss/len(loader):.2f} | Val MSE (in-train): {te_loss/len(loader):.2f}")

torch.save(model.state_dict(), STRICT_MODEL_PATH)
print(f"Modelo estricto guardado en {STRICT_MODEL_PATH} ({time.perf_counter()-t0:.1f}s)")

print("\n=== 2. EVALUACIÓN ZERO-LEAKAGE EN 4 REDES 100% NO VISTAS Y DE FAMILIAS DISJUNTAS ===")
model.eval()

TEST_SPECS = [
    ('Facebook SNAP', 'datasets/facebook_combined.txt', 'dataset_facebook_combined.csv'),
    ('Wiki-Vote SNAP', 'datasets/Wiki-Vote.txt', 'dataset_Wiki-Vote.csv'),
    ('Twitch Francia', 'datasets/twitch/FR/musae_FR_edges.csv', None),
    ('Email-Enron', 'datasets/Email-Enron.txt', 'dataset_Email-Enron.csv'),
]

for label, ds_path, csv_file in TEST_SPECS:
    G = prepare_graph(ds_path, escala_costos=12.0, seed=42)
    nodos = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodos)}
    n_gt1 = sum(1 for u in nodos if G.nodes[u]['cost'] > 1)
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

    with torch.no_grad():
        preds = model(x, edge_index).numpy()

    top20_gnn = set(nodos[i] for i in np.argsort(preds)[::-1][:20])
    top20_deg = set(sorted(nodos, key=lambda u: G.degree(u), reverse=True)[:20])
    top20_out = set(sorted(nodos, key=lambda u: G.out_degree(u), reverse=True)[:20])
    top20_pr = set(sorted(nodos, key=lambda u: pr[u], reverse=True)[:20])

    if csv_file is not None:
        df_sub = pd.read_csv(os.path.join(GT_DIR, csv_file))
        lbl_nodes = [int(r['node_id']) for _, r in df_sub.iterrows() if int(r['node_id']) in node_to_idx]
        ic_true = np.array([float(r['target_spread']) for _, r in df_sub.iterrows() if int(r['node_id']) in node_to_idx])
        gnn_pred = np.array([preds[node_to_idx[u]] for u in lbl_nodes])
        rmse = np.sqrt(np.mean((gnn_pred - ic_true) ** 2))
        mae = np.mean(np.abs(gnn_pred - ic_true))
        rho_ic, _ = spearmanr(gnn_pred, ic_true)
        step_idx = np.linspace(0, len(lbl_nodes) - 1, min(60, len(lbl_nodes)), dtype=int)
        sis_vals = [compute_sustained_influence(G, [lbl_nodes[i]], T=8, beta=0.02, delta=0.10, mc_simulations=15) for i in step_idx]
        rho_sis, _ = spearmanr(gnn_pred[step_idx], sis_vals)
        rho_ic_sis, _ = spearmanr(ic_true[step_idx], sis_vals)
    else:
        deg_sorted = sorted(nodos, key=lambda u: G.degree(u), reverse=True)
        idx_pool = list(np.linspace(0, 500, 25, dtype=int)) + list(np.linspace(550, len(deg_sorted) - 1, 25, dtype=int))
        lbl_nodes = [deg_sorted[i] for i in idx_pool]
        gnn_pred = np.array([preds[node_to_idx[u]] for u in lbl_nodes])
        ic_true = np.array([ic_model_spread(G, [u], mc_simulations=15) for u in lbl_nodes])
        sis_vals = [compute_sustained_influence(G, [u], T=8, beta=0.02, delta=0.10, mc_simulations=15) for u in lbl_nodes]
        rmse = np.sqrt(np.mean((gnn_pred - ic_true) ** 2))
        mae = np.mean(np.abs(gnn_pred - ic_true))
        rho_ic, _ = spearmanr(gnn_pred, ic_true)
        rho_sis, _ = spearmanr(gnn_pred, sis_vals)
        rho_ic_sis, _ = spearmanr(ic_true, sis_vals)

    print(f"\n[{label}] |V|={len(nodos):,} | Nodos c(u)>1: {n_gt1:,} ({100*n_gt1/len(nodos):.1f}%)")
    print(f"  Out-of-Domain RMSE={rmse:.2f}, MAE={mae:.2f} | ρ(GNN,IC)={rho_ic:.4f} | ρ(IC,SIS)={rho_ic_sis:.4f} | ρ(GNN,SIS)={rho_sis:.4f}")
    print(f"  Overlap Top-20 GNN vs Deg: {len(top20_gnn & top20_deg)}/20 | vs OutDeg: {len(top20_gnn & top20_out)}/20 | vs PR: {len(top20_gnn & top20_pr)}/20")
