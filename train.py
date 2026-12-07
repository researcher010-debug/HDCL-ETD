import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import SequenceDataset
from evaluate import predict


def make_loader(ds, batch_size, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def train_epochs(model, loader, epochs, lr, device, verbose_prefix=None):
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()                    
    history = []
    for ep in range(1, epochs + 1):
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)
        history.append((loss_sum / total, correct / total))
        if verbose_prefix is not None:
            print(f"{verbose_prefix} epoch {ep:3d}/{epochs} | "
                  f"loss {history[-1][0]:.4f} | acc {history[-1][1]:.4f}")
    return history

def train_centralized(model, X_train, y_train, cfg, device):
    ds = SequenceDataset(X_train, y_train, cfg["SEQ_LEN"])
    loader = make_loader(ds, cfg["BATCH_SIZE"], True, cfg["SEED"])
    t0 = time.perf_counter()
    hist = train_epochs(model, loader, cfg["EPOCHS"], cfg["LR"], device, verbose_prefix="  ")
    train_time = time.perf_counter() - t0
    log = pd.DataFrame(hist, columns=["loss", "train_acc"])
    log.index = np.arange(1, len(log) + 1)
    log.index.name = "epoch"
    return model, log, dict(training_time_s=train_time)

def dirichlet_partition(y, n_clients, alpha, seed, min_size):
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    for _ in range(1000):
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p, dtype=np.int64)) for p in parts]
    raise RuntimeError("Could not create a valid non-IID partition; increase alpha")


def fedavg(states, weights):
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    avg = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            avg[k] = sum(float(wi) * s[k].float() for wi, s in zip(w, states)).to(states[0][k].dtype)
        else:
            avg[k] = states[0][k].clone()
    return avg


def train_federated(global_model, X_train, y_train, test_ds, cfg, device):
    n_clients = cfg["NUM_CLIENTS"]
    parts = dirichlet_partition(y_train, n_clients, cfg["DIRICHLET_ALPHA"], cfg["SEED"],
                                min_size=max(cfg["SEQ_LEN"] * 2, cfg["MIN_CLIENT_SAMPLES"]))

    clients = []
    n_cls = int(y_train.max()) + 1
    print("  client partition (samples per class):")
    for k, idx in enumerate(parts):
        ds = SequenceDataset(X_train[idx], y_train[idx], cfg["SEQ_LEN"])
        clients.append(dict(ds=ds, n=len(ds)))
        print(f"    client {k:2d}: n={len(idx):6d} | {np.bincount(y_train[idx], minlength=n_cls).tolist()}")

    global_model.to(device)
    param_bytes = sum(p.numel() * p.element_size() for p in global_model.state_dict().values())
    rng = np.random.RandomState(cfg["SEED"])
    m = max(1, int(round(cfg["CLIENT_PARTICIPATION"] * n_clients)))

    rows, t_start = [], time.perf_counter()
    for rnd in range(1, cfg["ROUNDS"] + 1):
        selected = np.sort(rng.choice(n_clients, m, replace=False))
        global_state = copy.deepcopy(global_model.state_dict())
        states, weights, client_times, losses = [], [], [], []

        for k in selected:                                
            local = copy.deepcopy(global_model)
            local.load_state_dict(global_state)
            loader = make_loader(clients[k]["ds"], cfg["BATCH_SIZE"], True,
                                 cfg["SEED"] + 1000 * rnd + int(k))
            t0 = time.perf_counter()
            hist = train_epochs(local, loader, cfg["LOCAL_EPOCHS"], cfg["LR"], device)
            client_times.append(time.perf_counter() - t0)
            losses.append(hist[-1][0])
            states.append({n: t.detach().cpu() for n, t in local.state_dict().items()})
            weights.append(clients[k]["n"])

        t0 = time.perf_counter()                          
        global_model.load_state_dict(fedavg(states, weights))
        agg_time = time.perf_counter() - t0

        y_true, y_pred, _ = predict(global_model, test_ds, cfg["BATCH_SIZE"], device)
        acc = float((y_true == y_pred).mean())
        comm_mb = 2 * m * param_bytes / 1e6                
        rows.append(dict(round=rnd, clients=m,
                         mean_local_loss=float(np.average(losses, weights=weights)),
                         global_test_acc=acc,
                         client_time_s_mean=float(np.mean(client_times)),
                         communication_MB=comm_mb,
                         server_agg_time_s=agg_time))
        print(f"  round {rnd:2d}/{cfg['ROUNDS']} | local loss {rows[-1]['mean_local_loss']:.4f} "
              f"| global test acc {acc:.4f} | comm {comm_mb:.2f} MB")

    log = pd.DataFrame(rows).set_index("round")
    eff = dict(training_time_s=time.perf_counter() - t_start,
               client_computation_s_per_round=float(log["client_time_s_mean"].mean()),
               communication_MB_per_round=float(log["communication_MB"].mean()),
               server_aggregation_s_per_round=float(log["server_agg_time_s"].mean()))
    return global_model, log, eff
