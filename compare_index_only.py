"""Item 4 test (placeability only): index alone, trained on reward variant C, against
index + w*head. All policies are scored on the SAME turns and the SAME yardsticks:
  value     mean calibrated simulated immediate value of the pick (fully labelled turns)
  old top1  share of decidable turns where the pick is the argmax of the progress-based
            Eq. 7 target y (the old index target), with the paired change against the
            first checkpoint and its standard error
  silent    share of silent picks
  same      agreement with the first checkpoint's pick
The features do not depend on the reward, so every checkpoint can be scored on the
progress-reward dataset cache. Run from phase1_refactor WITHOUT REWARD_SOURCE set:

    PLACE_FEATURES=1 FEATURE_MODE=embeddings_plus_place python compare_index_only.py \
        --split val --checkpoints exports/<w0.05 policy>.pt exports/<variant C policy>.pt
"""
import argparse
import os

import numpy as np
import torch

import config
import export_decidability as ed
import recoverability_labels as rl

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoints", nargs="+", required=True)
ap.add_argument("--beta", type=float, default=0.9)
ap.add_argument("--split", default="val", choices=["val", "test", "train"])
args = ap.parse_args()
assert config.REWARD_SOURCE == "progress", "run without REWARD_SOURCE: scoring uses the progress-reward targets"

models = [ed.load_policy(p) for p in args.checkpoints]
ds = ed.build_test_dataset(args.beta, args.split, models[0][1]["training"]["split_seed"])

config.RECOV_LABEL_SOURCE, config.RECOV_SILENT_LABEL = "simvalue", 0.0
lab, mask, _ = rl.build_labels(ds.arms)
lab, mask = lab.view(-1, 3).numpy(), mask.view(-1, 3).numpy()
full = mask.all(axis=1)
silent = np.array([str(a.utterance or "").strip().lower() in config.SILENT_MARKERS
                   for a in ds.arms]).reshape(-1, 3)
y3 = ds.y.view(-1, 3).numpy()
yarg = y3.argmax(axis=1)
dec = (y3.max(axis=1) - y3.min(axis=1)) >= config.DECIDABLE_THRESHOLD
rows = np.arange(len(y3))
print(f"split={args.split} turns={len(y3)} fully labelled={int(full.sum())} decidable={int(dec.sum())} "
      f"best possible={lab[full].max(axis=1).mean():.4f} uniform pick={lab[full].mean():.4f}")

picks = []
for model, _ in models:
    model.eval()
    with torch.no_grad():
        index, _, head = model(ds.X, ds.role_ids, parts="all")
    score = index if head is None else index + model.recov_weight * head
    picks.append(score.view(-1, 3).cpu().numpy().argmax(axis=1))

for path, pick, (w, _) in zip(args.checkpoints, picks, models):
    d = (pick == yarg)[dec].astype(float) - (picks[0] == yarg)[dec]
    tag = "index only" if w.recov_head is None else f"index + {w.recov_weight:g}*head"
    print(f"\n{os.path.basename(path)}  [{tag}]")
    print(f"   value={lab[rows, pick][full].mean():.4f}  "
          f"old top1={(pick == yarg)[dec].mean():.3f} ({d.mean():+.3f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.3f})  "
          f"silent={silent[rows, pick][full].mean():.3f}  same={(pick == picks[0])[full].mean():.3f}")
