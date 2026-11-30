"""
Figures 2-3: test confusion matrices of the tuned random forest per position.

Drawn like src.eval.plot_position_confusion_matrices in the Study notebooks
(1x4, figsize=(7, 3), "Blues", no colorbar, values_format="d", suptitle
"Confusion Matrices for Tuned Models", tight_layout), saved like Jupyter's
inline backend (dpi=100, bbox_inches="tight"), then cropped to rows 80-276
(the suptitle is removed).

`--dpi N` (default 100) renders at N dpi instead, for print resolution: the
crop rows scale with N/100, and a run with N != 100 writes
figure_{2,3}_confusion_matrices_<N>dpi.png (with N-dpi metadata) and leaves the
100-dpi files alone. The paper uses the 600-dpi renders (--dpi 600).

Reads <run>/results/study_0N/test_predictions_tuned_rf.csv (written by the last
cell of Study_0N.ipynb) and writes <run>/figures/figure_{2,3}_confusion_matrices.png
plus <run>/results/confusion_matrices.csv (TN, FP, FN, TP and derived metrics).

Run from the repo root (defaults to the most recent run folder in outputs/):

    uv run python -m scripts.confusion_matrix_figures [RUN_DIR] [--dpi 600]
"""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # repo root, so `import src` works when run by path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix  # noqa: E402

from src.helpers import latest_run_dir  # noqa: E402

DPI = 100  # parsed before RUN_DIR, which takes the remaining argument
if "--dpi" in sys.argv:
    i = sys.argv.index("--dpi")
    DPI = int(sys.argv[i + 1])
    del sys.argv[i : i + 2]
SUFFIX = "" if DPI == 100 else f"_{DPI}dpi"

RUN_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run_dir()
POSITIONS = ["goalkeeper", "defender", "midfielder", "forward"]
CROP_TOP, CROP_BOTTOM = 80, 276  # rows kept from the 690x282 inline render


def render(matrices, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(7, 3))
    for ax, position in zip(axes, POSITIONS):
        disp = ConfusionMatrixDisplay(confusion_matrix=np.asarray(matrices[position]))
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(position.capitalize())
    plt.suptitle("Confusion Matrices for Tuned Models")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    if DPI == 100:
        assert im.size == (690, 282), im.size
        im.crop((0, CROP_TOP, im.width, CROP_BOTTOM)).save(out_path)
        return
    scale = DPI / 100
    expected = (round(690 * scale), round(282 * scale))
    assert all(abs(a - b) <= scale for a, b in zip(im.size, expected)), (im.size, expected)
    top, bottom = round(CROP_TOP * scale), round(CROP_BOTTOM * scale)
    a = np.asarray(im)
    for row in (top - 1, top, bottom - 1, bottom):  # the cut lines must fall on blank rows
        assert (a[row] == 255).all(), f"cut line at row {row} is not blank"
    im.crop((0, top, im.width, bottom)).save(out_path, dpi=(DPI, DPI))


def metrics(tn, fp, fn, tp):
    recall = tp / (tp + fn)
    spec = tn / (tn + fp)
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "n": tn + fp + fn + tp,
            "recall": 100 * recall, "specificity": 100 * spec,
            "balanced_accuracy": 100 * (recall + spec) / 2,
            "precision": 100 * tp / (tp + fp) if tp + fp else float("nan")}


def main():
    print(f"Run folder: {RUN_DIR}")
    (RUN_DIR / "figures").mkdir(exist_ok=True)
    rows = []
    for study, fig_no in ((1, 2), (2, 3)):
        pred = pd.read_csv(RUN_DIR / "results" / f"study_0{study}" / "test_predictions_tuned_rf.csv")
        mats = {}
        for position in POSITIONS:
            p = pred[pred["position"] == position]
            cm = confusion_matrix(p["y_true"], p["y_pred_tuned_rf"], labels=[0, 1])
            mats[position] = cm
            (tn, fp), (fn, tp) = cm
            rows.append({"study": study, "position": position, **metrics(tn, fp, fn, tp)})
        render(mats, RUN_DIR / "figures" / f"figure_{fig_no}_confusion_matrices{SUFFIX}.png")
    df = pd.DataFrame(rows)
    df.to_csv(RUN_DIR / "results" / "confusion_matrices.csv", index=False, float_format="%.1f")
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
