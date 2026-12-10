# uso: python src/train.py nome_run [checkpoint_da_cui_ripartire]
import csv
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CFG, CHECKPOINT_DIR, OUTPUT_DIR, SEED, TRAIN_IMG_DIR, TRAIN_PKL, get_device, set_seed
from data import df_to_gt_dict, load_annotations, split_by_video
from evaluation import compute_metrics
from model import PoseNet, masked_mse
from pose_data import PoseCrops
from predict import build_predictions, gt_boxes


def seed_worker(_):
    np.random.seed(torch.initial_seed() % 2 ** 32)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    tot, n = 0.0, 0
    for x, hm, w in loader:
        x, hm, w = x.to(device), hm.to(device), w.to(device)
        optimizer.zero_grad()
        loss = masked_mse(model(x), hm, w)
        loss.backward()
        optimizer.step()
        tot += loss.item() * len(x)
        n += len(x)
    return tot / n


@torch.no_grad()
def val_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for x, hm, w in loader:
        x, hm, w = x.to(device), hm.to(device), w.to(device)
        tot += masked_mse(model(x), hm, w).item() * len(x)
        n += len(x)
    return tot / n


def main(run="pose_v1", resume=None):
    set_seed()
    device = get_device()
    tr, va = split_by_video(load_annotations(TRAIN_PKL))
    gt = df_to_gt_dict(va)
    names = va.image_name.unique().tolist()

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(PoseCrops(tr, TRAIN_IMG_DIR, train=True), batch_size=CFG["batch_size"],
                              shuffle=True, num_workers=CFG["num_workers"], worker_init_fn=seed_worker,
                              generator=g, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(PoseCrops(va, TRAIN_IMG_DIR, train=False), batch_size=64,
                            shuffle=False, num_workers=CFG["num_workers"])

    model = PoseNet().to(device)
    if CFG["init_ckpt"] and not resume:
        model.load_state_dict(torch.load(CHECKPOINT_DIR / CFG["init_ckpt"], map_location="cpu")["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=CFG["lr_milestones"],
                                                     gamma=CFG["lr_gamma"])

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    log_path = OUTPUT_DIR / f"train_log_{run}.csv"
    best, wait, start = -1.0, 0, 1
    if resume:
        state = torch.load(CHECKPOINT_DIR / resume, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["epoch"] + 1, state.get("best", state["pckh"])
        for _ in range(state["epoch"]):
            scheduler.step()
        prev = resume.rsplit("_", 1)[0]
        if prev != run:
            shutil.copy(OUTPUT_DIR / f"train_log_{prev}.csv", log_path)
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoca", "train_loss", "val_loss", "pckh_val_box_veri", "secondi"])

    for epoch in range(start, CFG["epochs"] + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, optimizer, device)
        va_loss = val_loss(model, val_loader, device)
        preds = build_predictions(model, names, gt_boxes(gt), TRAIN_IMG_DIR, device)
        pckh = compute_metrics(gt, preds, verbose=False)["pckh_mean"]
        scheduler.step()
        sec = time.time() - t0
        print(f"epoca {epoch}: train {tr_loss:.6f}  val {va_loss:.6f}  pckh (box veri) {pckh:.4f}  {sec:.0f}s",
              flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{tr_loss:.6f}", f"{va_loss:.6f}", f"{pckh:.4f}", f"{sec:.0f}"])

        if pckh > best:
            best, wait = pckh, 0
        else:
            wait += 1
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                 "pckh": pckh, "best": best, "cfg": CFG}
        torch.save(state, CHECKPOINT_DIR / f"{run}_last.pth")
        if wait == 0:
            torch.save(state, CHECKPOINT_DIR / f"{run}_best.pth")
        elif wait >= CFG["patience"]:
            print(f"early stopping all'epoca {epoch}, migliore pckh {best:.4f}")
            break


if __name__ == "__main__":
    main(*sys.argv[1:])
