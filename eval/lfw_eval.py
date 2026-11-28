"""LFW test pairs (1000) through the service's own engine: same vs different cosine.

usage: python eval/lfw_eval.py MODEL_DIR [DATA_DIR]   (needs scikit-learn; downloads LFW, about 230 MB)
"""
import sys, json
import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_pairs
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from app.engine import Engine
M = sys.argv[1].rstrip("/") + "/"  # the folder holding det_10g.onnx and w600k_r50.onnx
eng = Engine(M + "det_10g.onnx", M + "w600k_r50.onnx")
d = fetch_lfw_pairs(subset="test", color=True, resize=1.0, slice_=None, funneled=True, data_home=sys.argv[2] if len(sys.argv) > 2 else None)
pairs, y = d.pairs, d.target
scale = 255.0 if pairs.max() <= 1.0 else 1.0
def vec(a):
    img = Image.fromarray((a * scale).clip(0, 255).astype("uint8"))
    f = eng.faces(img)
    if not f: return None
    # the centred face: LFW pictures are centred on their subject
    f.sort(key=lambda x: (x["box"][0] + x["box"][2] / 2 - .5) ** 2 + (x["box"][1] + x["box"][3] / 2 - .5) ** 2)
    return f[0]["vector"]
same, diff, miss = [], [], 0
for i, (p, t) in enumerate(zip(pairs, y)):
    a, b = vec(p[0]), vec(p[1])
    if a is None or b is None: miss += 1; continue
    (same if t == 1 else diff).append(float(a @ b))
    if i % 100 == 0: print(i, flush=True)
same, diff = np.array(same), np.array(diff)
best = max(((np.mean(same >= t) + np.mean(diff < t)) / 2, t) for t in np.arange(0.05, 0.7, 0.01))
out = {"pairs": len(y), "no_face": miss, "same_n": len(same), "diff_n": len(diff),
       "same_pct": {q: round(float(np.percentile(same, q)), 3) for q in (1, 5, 50)},
       "diff_pct": {q: round(float(np.percentile(diff, q)), 3) for q in (50, 95, 99, 100)},
       "best_threshold": round(float(best[1]), 2), "accuracy_at_best": round(float(best[0]), 4),
       "at_0.30": [round(float(np.mean(same >= .30)), 4), round(float(np.mean(diff < .30)), 4)],
       "at_0.40": [round(float(np.mean(same >= .40)), 4), round(float(np.mean(diff < .40)), 4)]}
print(json.dumps(out)); 
