"""Reverse-engineer a trained run: find the key frequencies, check the algorithm,
and track progress measures over every checkpoint.

    python analyze.py --run runs/p113

Writes <run>/results.json and figures to <run>/figures (or --figures).
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from grokking import fourier
from grokking.data import all_pairs
from grokking.model import Transformer

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
TRAIN, TEST, EXCL, RESTR, NORM = "#2b6cb0", "#c05621", "#6b46c1", "#2f855a", "#4a5568"


def load(path: Path, cfg: dict) -> Transformer:
    m = Transformer(**cfg)
    sd = torch.load(path, map_location="cpu")
    m.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    return m.eval()


@torch.no_grad()
def grid_logits(model: Transformer, tokens: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
    return model(tokens, cache).double()


def ce(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return F.cross_entropy(logits, labels).item()


def key_frequencies(fve: torch.Tensor, min_fve: float, min_neurons: int) -> tuple[list[int], torch.Tensor]:
    best, k = fve.max(dim=1)
    k = k + 1
    counts = torch.bincount(k[best >= min_fve], minlength=fve.shape[1] + 1)
    freqs = [int(f) for f in torch.nonzero(counts >= min_neurons).flatten()]
    return sorted(freqs), counts


def excluded_restricted(logits: torch.Tensor, p: int, dirs: torch.Tensor):
    """logits: (p*p, p). Project the (a, b) dependence of every output logit onto the
    key-frequency directions cos/sin(w(a+b)). Excluded = logits minus that projection.
    Restricted = the projection plus each logit's mean over (a, b)."""
    L = logits.T.reshape(p, p, p)  # (c, a, b)
    coef = torch.einsum("cab,dab->cd", L, dirs)
    proj = torch.einsum("cd,dab->cab", coef, dirs)
    excluded = (L - proj).reshape(p, -1).T
    restricted = (proj + L.mean((1, 2), keepdim=True)).reshape(p, -1).T
    return excluded, restricted


def cosine_r2(logits: torch.Tensor, p: int, freqs: list[int]) -> float:
    """R^2 of a least-squares fit of the centred logits to sum_k a_k cos(w_k (a + b - c))."""
    a = torch.arange(p, dtype=torch.float64)
    s = (a[:, None, None] + a[None, :, None] - a[None, None, :])  # (a, b, c)
    X = torch.stack([torch.cos(2 * math.pi * k / p * s).flatten() for k in freqs], 1)
    y = logits.reshape(p, p, p).flatten()
    y = y - logits.reshape(p, p, p).mean((0, 1), keepdim=True).expand(p, p, p).flatten()
    coef = torch.linalg.lstsq(X, y[:, None]).solution
    resid = y - (X @ coef).flatten()
    return 1 - resid.pow(2).sum().item() / y.pow(2).sum().item()


def first_step(rows: list[dict], key: str, thresh: float) -> int | None:
    for r in rows:
        if r[key] >= thresh:
            return r["step"]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/p113"))
    ap.add_argument("--figures", type=Path, default=None)
    ap.add_argument("--min-fve", type=float, default=0.85,
                    help="a neuron counts toward a frequency if that frequency explains this much of its variance")
    ap.add_argument("--min-neurons", type=int, default=10)
    args = ap.parse_args()
    figdir = args.figures or args.run / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((args.run / "config.json").read_text())
    mcfg, p = cfg["model"], cfg["model"]["p"]
    split = torch.load(args.run / "split.pt")
    tr, te = split["train_idx"], split["test_idx"]
    tokens, labels = all_pairs(p)
    metrics = [json.loads(l) for l in (args.run / "metrics.jsonl").read_text().splitlines()]

    # ---- Final model: which frequencies did it pick? ----
    final = load(args.run / "model.pt", mcfg)
    cache: dict = {}
    logits = grid_logits(final, tokens, cache)
    fve = fourier.neuron_fve(cache["mlp_act"], p)
    freqs, counts = key_frequencies(fve, args.min_fve, args.min_neurons)
    best_fve, best_k = fve.max(1)
    alive = cache["mlp_act"].abs().sum(0) > 0
    clustered = (best_fve >= args.min_fve) & torch.isin(best_k + 1, torch.tensor(freqs))
    print("key frequencies:", freqs)

    B = fourier.basis(p)
    emb_final = fourier.freq_norms(B @ final.W_E[:p].detach().double())
    first_ckpt = sorted((args.run / "ckpts").glob("step_*.pt"))[0]
    emb_init = fourier.freq_norms(B @ load(first_ckpt, mcfg).W_E[:p].detach().double())

    r2 = cosine_r2(logits, p, freqs)
    dirs = fourier.sum_directions(p, freqs)
    excl, restr = excluded_restricted(logits, p, dirs)

    # ---- Progress measures over training ----
    prog = []
    for path in sorted((args.run / "ckpts").glob("step_*.pt")):
        step = int(path.stem.split("_")[1])
        m = load(path, mcfg)
        lg = grid_logits(m, tokens)
        ex, rs = excluded_restricted(lg, p, dirs)
        emb = fourier.freq_norms(B @ m.W_E[:p].detach().double()).pow(2)
        prog.append(dict(
            step=step,
            train_loss=ce(lg[tr], labels[tr]),
            test_loss=ce(lg[te], labels[te]),
            excluded_loss=ce(ex[tr], labels[tr]),
            restricted_loss=ce(rs[te], labels[te]),
            weight_sq=sum(t.detach().pow(2).sum().item() for t in m.parameters()),
            emb_key_share=(emb[[k - 1 for k in freqs]].sum() / emb.sum()).item(),
        ))

    results = dict(
        p=p, n_train=len(tr), n_test=len(te), steps=cfg["steps"],
        train_seconds=metrics[-1]["seconds"],
        key_frequencies=freqs,
        neurons_per_key_frequency={k: int(counts[k]) for k in freqs},
        mlp_neurons=mcfg["d_mlp"], neurons_alive=int(alive.sum()),
        neurons_explained_by_one_key_frequency=int(clustered.sum()),
        min_fve=args.min_fve,
        embedding_norm_share_in_key_frequencies=prog[-1]["emb_key_share"],
        logit_r2_sum_of_cosines=r2,
        final=dict(train_loss=ce(logits[tr], labels[tr]), test_loss=ce(logits[te], labels[te]),
                   train_acc=(logits[tr].argmax(1) == labels[tr]).float().mean().item(),
                   test_acc=(logits[te].argmax(1) == labels[te]).float().mean().item(),
                   excluded_loss_train=ce(excl[tr], labels[tr]),
                   restricted_loss_test=ce(restr[te], labels[te]),
                   restricted_acc_test=(restr[te].argmax(1) == labels[te]).float().mean().item()),
        milestones=dict(
            train_acc_99=first_step(metrics, "train_acc", 0.99),
            test_acc_50=first_step(metrics, "test_acc", 0.5),
            test_acc_99=first_step(metrics, "test_acc", 0.99),
        ),
        progress=prog,
    )
    (args.run / "results.json").write_text(json.dumps(results, indent=2))

    # ---- Figures ----
    steps = [r["step"] for r in metrics]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(steps, [r["train_loss"] for r in metrics], c=TRAIN, label="train")
    ax[0].plot(steps, [r["test_loss"] for r in metrics], c=TEST, label="test")
    ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("cross-entropy"); ax[0].legend()
    ax[1].plot(steps, [r["train_acc"] for r in metrics], c=TRAIN, label="train")
    ax[1].plot(steps, [r["test_acc"] for r in metrics], c=TEST, label="test")
    ax[1].set_xlabel("step"); ax[1].set_ylabel("accuracy"); ax[1].legend()
    fig.suptitle(f"(a + b) mod {p}, {len(tr)} of {p * p} pairs seen in training")
    fig.tight_layout(); fig.savefig(figdir / "grokking.png"); plt.close(fig)

    ks = torch.arange(1, fourier.n_freqs(p) + 1)
    fig, ax = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
    for a_, v, title in ((ax[0], emb_init, f"step 0"), (ax[1], emb_final, f"step {cfg['steps']}")):
        colors = [TEST if int(k) in freqs else NORM for k in ks]
        a_.bar(ks, v, color=colors, width=0.8)
        a_.set_ylabel("norm"); a_.set_title(f"embedding W_E in the Fourier basis, {title}", loc="left")
    ax[1].set_xlabel("frequency k")
    fig.tight_layout(); fig.savefig(figdir / "embedding_fourier.png"); plt.close(fig)

    ps = [r["step"] for r in prog]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ps, [r["train_loss"] for r in prog], c=TRAIN, label="train")
    ax[0].plot(ps, [r["test_loss"] for r in prog], c=TEST, label="test")
    ax[0].plot(ps, [r["excluded_loss"] for r in prog], c=EXCL, label="excluded (train)")
    ax[0].plot(ps, [r["restricted_loss"] for r in prog], c=RESTR, label="restricted (test)")
    ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("cross-entropy")
    ax[0].legend(fontsize=7)
    ax[1].plot(ps, [r["weight_sq"] for r in prog], c=NORM)
    ax[1].set_xlabel("step"); ax[1].set_ylabel("sum of squared weights")
    ax2 = ax[1].twinx()
    ax2.plot(ps, [r["emb_key_share"] for r in prog], c=TEST, ls="--")
    ax2.set_ylabel("share of embedding norm\nin key frequencies", color=TEST)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout(); fig.savefig(figdir / "progress_measures.png"); plt.close(fig)

    acts = cache["mlp_act"].T.reshape(-1, p, p)
    fig, ax = plt.subplots(1, len(freqs) + 1, figsize=(2.1 * (len(freqs) + 1), 2.4),
                           gridspec_kw={"width_ratios": [2.2] + [1] * len(freqs)})
    shown = counts[1:].clone()
    ax[0].bar(ks, shown, color=[TEST if int(k) in freqs else NORM for k in ks])
    ax[0].set_xlabel("frequency k"); ax[0].set_ylabel("neurons")
    ax[0].set_title(f"FVE >= {args.min_fve}", loc="left")
    for a_, k in zip(ax[1:], freqs):
        members = torch.nonzero(clustered & (best_k + 1 == k)).flatten()
        n = members[fve[members, k - 1].argmax()]
        a_.imshow(acts[n].numpy(), cmap="magma", origin="lower")
        a_.set_title(f"neuron {int(n)}, k={k}"); a_.set_xticks([]); a_.set_yticks([])
        a_.set_xlabel("b"); a_.set_ylabel("a")
    fig.tight_layout(); fig.savefig(figdir / "neurons.png"); plt.close(fig)

    pat = cache["pattern"][:, :, 0].reshape(p, p, -1)  # "=" attending to a
    fig, ax = plt.subplots(1, mcfg["n_heads"], figsize=(2.2 * mcfg["n_heads"], 2.4))
    for h in range(mcfg["n_heads"]):
        ax[h].imshow(pat[:, :, h].numpy(), cmap="viridis", origin="lower", vmin=0, vmax=1)
        ax[h].set_title(f"head {h}"); ax[h].set_xticks([]); ax[h].set_yticks([])
        ax[h].set_xlabel("b"); ax[h].set_ylabel("a")
    fig.suptitle('attention from "=" to a, over every (a, b)')
    fig.tight_layout(); fig.savefig(figdir / "attention.png"); plt.close(fig)

    f = results["final"]
    print(f"test acc {f['test_acc']:.4f}  restricted acc {f['restricted_acc_test']:.4f}  "
          f"excluded loss {f['excluded_loss_train']:.3g}  logit R^2 {r2:.3f}")
    print(f"figures in {figdir}")


if __name__ == "__main__":
    main()
