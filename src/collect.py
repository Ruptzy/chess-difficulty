"""Gather every number the slide deck needs into one JSON file."""
import json

from common import DATA, OUT


def load(name):
    f = OUT / name
    return json.load(open(f)) if f.exists() else None


data = {k: load(f"{k}.json") for k in ["eda", "baseline", "tuning", "cnn", "maia", "results", "demo", "baseline_eval", "cnn_eval", "maia_eval", "pro_finetune", "ci", "maia_run2", "extra_baselines", "maia_boardonly", "cnn_run2", "cnn_gridbest", "gb_seeds"]}
prog = {}
for p in ["lichess", "lichessB", "pro", "cb"]:
    f = DATA / p / "progress.json"
    if f.exists():
        prog[p] = json.load(open(f))
data["progress"] = prog
json.dump(data, open(OUT / "deck_data.json", "w"), indent=1)
print("wrote deck_data.json; present:", [k for k, v in data.items() if v])
