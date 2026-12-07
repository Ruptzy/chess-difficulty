"""Assemble project_notebook.ipynb: the project's code, results tables and figures in one file."""
import base64
import json
from pathlib import Path

from common import OUT

SRC = Path(__file__).parent
ROOT = SRC.parent
FIG = OUT / "fig"
D = json.load(open(OUT / "deck_data.json"))
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(src, images=()):
    outs = []
    for name in images:
        f = FIG / name
        if f.exists():
            outs.append({"output_type": "display_data", "metadata": {},
                         "data": {"image/png": base64.b64encode(f.read_bytes()).decode(), "text/plain": [name]}})
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": outs, "source": src})


def source(name):
    return f"# ---- src/{name} ----\n" + (SRC / name).read_text(encoding="utf-8-sig")


def table(rows, header):
    out = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        out += "| " + " | ".join(str(c) for c in r) + " |\n"
    return out


E, R = D["eda"], D["results"]
md("# How hard is this chess position for a human?\n\nDeep Learning final project. Supervised task: predict whether the "
   "move a player is about to make will lose 10 or more win-probability points, from the position, the player's rating "
   "and their clock.\n\nThis notebook collects the project's code with the saved results and figures. The scripts in `src/` "
   "are what was actually run; outputs shown here were produced by those runs.")
md("## 1. Data\n\nBuilt from the raw Lichess monthly database (standard rated games, October and November 2026), streamed and "
   "filtered on the fly. Only games that already carry engine evaluations are kept; bullet games and bots are dropped; six "
   f"rating bands are capped so they are balanced.\n\n- Games kept: **{E['games']:,}**\n- Positions after filters: **{E['positions']:,}**\n"
   f"- Mistake rate (positive class): **{E['mistake_rate']*100:.1f}%**\n\n"
   + table([[k, f"{v['games']:,}", f"{v['positions']:,}", f"{v['mistake_rate']*100:.1f}%"] for k, v in E["split"].items()],
           ["Split (by game)", "Games", "Positions", "Mistake rate"]))
code(source("common.py"))
code(source("build_lichess.py"))
code(source("label_pro.py"))
md("## 2. Preprocessing and features\n\n"
   "- **Missing values:** games without engine evaluations are dropped; a missing clock is filled with a neutral value and flagged.\n"
   "- **Filtering:** the first five moves, positions with under 30 seconds on the clock and already-lost positions are removed.\n"
   "- **Encoding:** boards are stored as 12 bitboards from the mover's point of view and unpacked into 17 planes of 8x8 "
   "(12 piece planes, 4 castling planes, 1 en-passant plane).\n"
   "- **Normalisation:** the 29 side features are standardised with training-set statistics only.\n"
   "- **Image sizing and augmentation:** for the image model each position is drawn as a 128x128 picture; training pictures "
   "get a random colour scheme, brightness and noise.\n"
   "- **Split:** 80 / 10 / 10 by whole game.")
code(source("dataset.py"))
md("## 3. Exploratory data analysis")
code(source("eda.py"), ["eda_rating_hist.png", "eda_rate_by_band.png", "eda_rate_by_move.png", "eda_rate_by_clock.png",
                        "eda_drop_hist.png", "eda_legal_eval.png"])
if (OUT / "feature_importance.json").exists():
    fi = json.load(open(OUT / "feature_importance.json"))
    md("### Feature importance\n\nPermutation importance of the boosted-tree benchmark on the test set: the drop in ROC AUC "
       "when one group of features is shuffled.\n\n" + table([[k, f"{v:.3f}"] for k, v in fi["auc_drop"].items()],
                                                             ["Feature group", "Drop in ROC AUC"]))
    code(source("feature_importance.py"))
md("## 4. Benchmark models\n\n" + table([[k, f"{v['roc_auc']:.3f}", f"{v['pr_auc']:.3f}", f"{v['log_loss']:.3f}"]
                                          for k, v in D["baseline"]["metrics"].items()], ["Model", "ROC AUC", "Avg precision", "Log loss"]))
code(source("baseline.py"))
md("## 5. Deep learning models\n\n### 5a. Residual CNN from scratch")
code(source("model.py"))
code(source("train_cnn.py"))
if D.get("tuning"):
    md("### Tuning grid (400,000-position subset, validation set)\n\n" + table(
        [[r["filters"], r["blocks"], r["lr"], r["dropout"], r["wd"], f"{r['val_roc_auc']:.4f}", f"{r['val_log_loss']:.4f}", r["epochs_run"]]
         for r in D["tuning"]], ["Filters", "Blocks", "LR", "Dropout", "Weight decay", "Val ROC AUC", "Val log loss", "Epochs"]))
px = json.load(open(OUT / "pixels.json"))
md("### 5b. Image CNN on board pictures\n\nEvery position is drawn as a 128x128 picture and the network sees only the pixels. "
   f"Test ROC AUC **{px['test']['roc_auc']:.3f}**, average precision {px['test']['pr_auc']:.3f}, "
   f"{px['params_m']:.1f} million parameters, {px['minutes']:.0f} minutes of training.")
cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "source": source("train_pixels.py"), "outputs": [
    {"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(
        (OUT / "board_images_sheet.png").read_bytes()).decode(), "text/plain": ["board_images_sheet.png"]}}]})
md("### 5c. Transfer learning: fine-tuning Maia-2")
code(source("maia_transfer.py"))
md("## 6. Results on the held-out test set\n\n" + table(
    [[k, f"{v['roc_auc']:.3f}", f"{v['pr_auc']:.3f}", f"{v['log_loss']:.3f}", f"{v['brier']:.4f}"] for k, v in R["models"].items()],
    ["Model", "ROC AUC", "Avg precision", "Log loss", "Brier"])
   + f"| CNN on board pictures | {px['test']['roc_auc']:.3f} | {px['test']['pr_auc']:.3f} | {px['test']['log_loss']:.3f} | {px['test']['brier']:.4f} |\n")
code(source("analyze.py"), ["res_compare.png", "res_curves.png", "res_calibration.png", "res_deciles.png", "res_slices.png", "res_training.png"])
md("## 7. Error analysis, rating sweep, master test and scoring demo")
code(source("infer.py"))
code(source("viz.py"))
code(source("demo.py"), ["demo_rating_sweep.png", "demo_examples.png", "demo_saliency.png", "pro_results.png", "pro_examples.png"])
if D.get("demo"):
    md("### Scoring one position for several ratings\n\n`infer.difficulty(model, ck, fen)` for FEN `" + D["demo"]["demo_fen"] + "`:\n\n"
       + table([[k, f"{v*100:.1f}%"] for k, v in D["demo"]["demo_scores"].items()], ["Rating", "Chance of a mistake"]))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(ROOT / "project_notebook.ipynb", "w", encoding="utf-8"), indent=1)
print("wrote", ROOT / "project_notebook.ipynb")
