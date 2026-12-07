"""
HDCL-ETD: Hybrid Deep Convolutional Learning Framework for Enhanced Threat Detection

Usage examples
--------------
  python main.py --dataset toniot     --mode federated          # proposed HDCL-ETD (FL)
  python main.py --dataset cicids2017 --mode federated
  python main.py --dataset toniot     --mode centralized        # 50-epoch centralized training
  # ablation (Tables 6 / 9)
  python main.py --dataset toniot --model lstm
  python main.py --dataset toniot --model cnn
  python main.py --dataset toniot --fs none                     # CNN-LSTM, no feature selection
  python main.py --dataset toniot --fs chi2                     # single selector (ig|chi2|rfe|mad|dr|l1|rf|et)
  python main.py --dataset toniot --no-zscore                   # hybrid selection without Z-score
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

CONFIG = dict(
    SEED=42,
    DATA_DIR="Data/Source",
    RESULTS_DIR="Results",
    TEST_SIZE=0.30,                 

    MI_NEIGHBORS=3,                 
    RFE_ESTIMATORS=100,             
    FS_MAX_SAMPLES=None,          


    CONV_FILTERS=(32, 64),
    KERNEL_SIZE=3,
    LSTM_LAYERS=1,
    LSTM_HIDDEN=64,
    SEQ_LEN=10,

    LR=1e-3,                    
    BATCH_SIZE=128,
    EPOCHS=50,                     


    NUM_CLIENTS=10,
    ROUNDS=10,
    LOCAL_EPOCHS=2,
    CLIENT_PARTICIPATION=1.0,
    DIRICHLET_ALPHA=0.5,            
    MIN_CLIENT_SAMPLES=50,
)

DATASETS = {
    "toniot": dict(
        folder="ToN-IoT",
        label_candidates=["type", "label"],         
        drop_columns=["ts", "src_ip", "dst_ip"],    
        exclude_classes=[],
        samples_per_class=None,
        n_select=28,
    ),
    "cicids2017": dict(
        folder="CICIDS2017",
        label_candidates=["Attack Type", "Label"],
        drop_columns=["Flow ID", "Source IP", "Destination IP", "Timestamp"],
        exclude_classes=["BENIGN", "Normal Traffic", "Normal"],   
        samples_per_class=2500,                            
        n_select=26,
    ),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser(description="HDCL-ETD")
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--mode", default="federated", choices=["federated", "centralized"])
    p.add_argument("--model", default="cnn_lstm", choices=["cnn_lstm", "cnn", "lstm"])
    p.add_argument("--fs", default="hybrid",
                   choices=["hybrid", "none", "ig", "chi2", "rfe", "mad", "dr", "l1", "rf", "et"])
    p.add_argument("--no-zscore", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    from data import SequenceDataset, prepare_data
    from evaluate import efficiency_metrics, full_report
    from feature_selection import select_features
    from model import build_model, count_parameters
    from train import train_centralized, train_federated

    args = parse_args()
    cfg, ds_cfg = CONFIG, DATASETS[args.dataset]
    device = torch.device(args.device)
    set_seed(cfg["SEED"])

    tag = f"{args.dataset}_{args.mode}_{args.model}_fs-{args.fs}" + ("_noz" if args.no_zscore else "")
    out_dir = Path(cfg["RESULTS_DIR"]) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== HDCL-ETD | {tag} | device={device} ===")

    print("[1] Loading and preprocessing data")
    d = prepare_data(ds_cfg, cfg, use_zscore=not args.no_zscore)
    Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    class_names, feat = d["class_names"], d["feature_names"]

    if args.fs == "none":
        print("[2] Feature selection skipped (all features used)")
        sel = np.arange(len(feat))
    else:
        print(f"[2] Feature selection ({args.fs}) -> top {ds_cfg['n_select']}")
        t0 = time.perf_counter()
        sel, ranking = select_features(Xtr, ytr, feat, ds_cfg["n_select"], args.fs, cfg)
        ranking.to_csv(out_dir / "feature_ranking.csv", index=False)
        print(f"  done in {time.perf_counter() - t0:.1f}s")
    selected_names = [feat[i] for i in sel]
    (out_dir / "selected_features.txt").write_text("\n".join(selected_names))
    print(f"  selected {len(sel)} features: {selected_names}")
    Xtr, Xte = Xtr[:, sel], Xte[:, sel]

    train_ds = SequenceDataset(Xtr, ytr, cfg["SEQ_LEN"])
    test_ds = SequenceDataset(Xte, yte, cfg["SEQ_LEN"])

    set_seed(cfg["SEED"])
    model = build_model(args.model, Xtr.shape[1], len(class_names), cfg)
    print(f"[3] Model {args.model}: {count_parameters(model):,} trainable parameters")

    print(f"[4] Training ({args.mode})")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if args.mode == "centralized":
        model, log, eff = train_centralized(model, Xtr, ytr, cfg, device)
    else:
        model, log, eff = train_federated(model, Xtr, ytr, test_ds, cfg, device)
    log.to_csv(out_dir / "training_log.csv")
    torch.save(model.state_dict(), out_dir / "model.pt")

    print("[5] Evaluation")
    tr_table, tr_sum = full_report(model, train_ds, class_names, "training", out_dir, tag,
                                   cfg["BATCH_SIZE"], device)
    te_table, te_sum = full_report(model, test_ds, class_names, "testing", out_dir, tag,
                                   cfg["BATCH_SIZE"], device)
    eff.update(efficiency_metrics(model, test_ds, cfg["BATCH_SIZE"], device))

    print("\nTraining phase (70%):\n" + tr_table.to_string(index=False))
    print("\nTesting phase (30%):\n" + te_table.to_string(index=False))

    summary = dict(run=tag, n_features=len(sel), selected_features=selected_names,
                   classes=class_names, train_summary=tr_sum, test_summary=te_sum,
                   test_average=te_table.iloc[-1, 1:].to_dict(), efficiency=eff,
                   config={k: v for k, v in cfg.items()})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\nEfficiency:", json.dumps(eff, indent=2))
    print(f"\nAll outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
