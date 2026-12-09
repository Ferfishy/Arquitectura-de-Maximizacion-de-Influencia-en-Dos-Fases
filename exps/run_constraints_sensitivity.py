"""
exps/run_constraints_sensitivity.py
===================================
Pruebas de sensibilidad frente a recortes del 50% en presupuesto (B=25, D=8)
y en horizonte temporal (B=50, D=4) sobre las 4 redes de gran escala.

Guarda la salida en 'results/logs/resultados_sensibilidad_restricciones.txt'.
"""

import os
import sys
import io

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import main as main_module

LARGE_DATASETS = [
    'datasets/deezer_europe_edges.csv',
    'datasets/Email-Enron.txt',
    'datasets/soc-Epinions1.txt',
    'datasets/Slashdot0811.txt',
]

SCENARIOS = [
    ("ESCENARIO 1: RESTRICCIÓN PRESUPUESTARIA SEVERA (B=25, D=8, k'=20)", 25, 8, 20),
    ("ESCENARIO 2: RESTRICCIÓN TEMPORAL ESTRICTA / CAMPAÑA RELÁMPAGO (B=50, D=4, k'=20)", 50, 4, 20),
]

LOGS_DIR = os.path.join(REPO_ROOT, 'results', 'logs')
os.makedirs(LOGS_DIR, exist_ok=True)
OUT_FILE = os.path.join(LOGS_DIR, 'resultados_sensibilidad_restricciones.txt')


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
    with open(OUT_FILE, 'w', encoding='utf-8') as f_p:
        orig_stdout = sys.stdout
        sys.stdout = Tee(orig_stdout, f_p)
        try:
            for sc_name, b_val, d_val, kp_val in SCENARIOS:
                print("\n" + "*" * 78)
                print(f"  {sc_name}")
                print("*" * 78)
                main_module.PRESUPUESTO = b_val
                main_module.DEADLINE = d_val
                main_module.K_PRIME = kp_val
                for ds in LARGE_DATASETS:
                    print("\n" + "#" * 70)
                    print(f"  EJECUTANDO main.py SOBRE: {ds} | B={b_val}, D={d_val}, k'={kp_val}")
                    print("#" * 70 + "\n")
                    main_module.DATASET = ds
                    main_module.main()
        finally:
            sys.stdout = orig_stdout

    print(f"\n[OK] Resultados guardados en: {OUT_FILE}")
