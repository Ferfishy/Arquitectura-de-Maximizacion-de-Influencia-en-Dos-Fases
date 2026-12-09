"""
exps/run_large_main.py
======================
Ejecuta el pipeline principal (main.py) sobre las 4 redes de gran escala:
  - Deezer Europe (28,281 nodos)
  - Email-Enron (36,692 nodos)
  - soc-Epinions1 (75,879 nodos)
  - Slashdot0811 (77,360 nodos)

Guarda la salida en 'results/logs/resultados_main_grafos_grandes.txt'.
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

LOGS_DIR = os.path.join(REPO_ROOT, 'results', 'logs')
os.makedirs(LOGS_DIR, exist_ok=True)
OUT_FILE = os.path.join(LOGS_DIR, 'resultados_main_grafos_grandes.txt')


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
            for ds in LARGE_DATASETS:
                print("\n" + "#" * 70)
                print(f"  EJECUTANDO main.py SOBRE: {ds}")
                print("#" * 70 + "\n")
                main_module.DATASET = ds
                main_module.main()
        finally:
            sys.stdout = orig_stdout

    print(f"\n[OK] Resultados guardados en: {OUT_FILE}")
