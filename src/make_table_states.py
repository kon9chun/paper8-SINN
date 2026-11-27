"""Build the LaTeX body of the seven-load-state table from the evaluation JSONs."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_DIR

CONFIGS = ["S", "R1", "R2", "S+R1", "S+R2", "R1+R2", "S+R1+R2"]
LABEL = {
    "S": "S (source)",
    "R1": "R1 (edge 1 active)",
    "R2": "R2 (edge 2 active)",
    "S+R1": "S + R1",
    "S+R2": "S + R2",
    "R1+R2": "R1 + R2",
    "S+R1+R2": "S + R1 + R2",
}
ARCHS = [("fno", "FNO-5P"), ("cnn", "CNN"), ("pod", "POD")]


def fmt(v):
    if v < 10:
        return "%.3f" % v
    return "%d" % round(v)


def main():
    data, have = {}, []
    for key, _ in ARCHS:
        p = os.path.join(OUT_DIR, "result_12_e2e3_%s.json" % key)
        if os.path.exists(p):
            data[key] = json.load(open(p))
            have.append(key)
    print("% loaded:", have)
    head = "Load state & SINN & " + " & ".join(n for k, n in ARCHS if k in data) + r" & Ground truth \\"
    print(head)
    print(r"\midrule")
    for i, c in enumerate(CONFIGS):
        if i == 3:
            print(r"\midrule")
        row = [LABEL[c], fmt(data[have[0]][c]["sinn_rmse"])]
        for k in have:
            row.append(fmt(data[k][c]["e2e_rmse"]))
        row.append(data[have[0]][c]["truth"])
        print(" & ".join(row) + r" \\")


if __name__ == "__main__":
    main()
