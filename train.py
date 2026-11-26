"""Train a one-layer transformer on (a + b) mod p until it groks.

Full-batch AdamW with heavy weight decay, as in Nanda et al. (2023).
Writes metrics.jsonl, checkpoints and the final model to --out.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from grokking.data import all_pairs, split
from grokking.model import Transformer


def loss_and_acc(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    # float64 log-softmax: in float32 the train loss hits the precision floor late in
    # training and the optimiser starts to spike ("slingshots").
    loss = F.cross_entropy(logits.double(), labels).item()
    acc = (logits.argmax(-1) == labels).float().mean().item()
    return loss, acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--frac-train", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--out", type=Path, default=Path("runs/p113"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    # Once the train loss is ~1e-7, gradients and Adam's second moments fall into the
    # subnormal float range, and x86 CPUs process subnormals very slowly. Without this,
    # step time grew about 5x between step 1000 and step 6000.
    torch.set_flush_denormal(True)
    (args.out / "ckpts").mkdir(parents=True, exist_ok=True)

    tokens, labels = all_pairs(args.p)
    train_idx, test_idx = split(args.p, args.frac_train, args.seed)
    x_tr, y_tr = tokens[train_idx], labels[train_idx]
    x_te, y_te = tokens[test_idx], labels[test_idx]

    model = Transformer(p=args.p)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))

    meta = dict(vars(args), out=str(args.out), model=model.config(),
                n_train=len(train_idx), n_test=len(test_idx))
    (args.out / "config.json").write_text(json.dumps(meta, indent=2))
    torch.save({"train_idx": train_idx, "test_idx": test_idx}, args.out / "split.pt")

    log = open(args.out / "metrics.jsonl", "w")
    t0 = time.time()
    grokked_at = None
    for step in range(args.steps + 1):
        logits = model(x_tr)
        loss = F.cross_entropy(logits.double(), y_tr)

        if step % args.log_every == 0:
            with torch.no_grad():
                tr_loss, tr_acc = loss_and_acc(logits, y_tr)
                te_loss, te_acc = loss_and_acc(model(x_te), y_te)
            row = dict(step=step, train_loss=tr_loss, test_loss=te_loss,
                       train_acc=tr_acc, test_acc=te_acc, seconds=round(time.time() - t0, 1))
            log.write(json.dumps(row) + "\n")
            log.flush()
            if grokked_at is None and te_acc >= 0.99:
                grokked_at = step
            if step % (args.log_every * 20) == 0:
                print(f"step {step:6d}  train {tr_loss:.2e} ({tr_acc:.3f})  "
                      f"test {te_loss:.2e} ({te_acc:.3f})  {row['seconds']:.0f}s", flush=True)

        if step % args.ckpt_every == 0:
            torch.save(model.state_dict(), args.out / "ckpts" / f"step_{step:06d}.pt")

        if step == args.steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    log.close()
    torch.save({"config": model.config(), "state_dict": model.state_dict()}, args.out / "model.pt")
    print(f"done in {time.time() - t0:.0f}s; test accuracy first >= 99% at step {grokked_at}")


if __name__ == "__main__":
    main()
