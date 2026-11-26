# grokking-circuits

A one-layer transformer learns `(a + b) mod 113`. It memorises the training set in 150 steps, sits near chance on held-out pairs for about 4,000 more, then generalises. This repo trains it on a laptop CPU and reads the algorithm it ends up with straight out of the weights: three Fourier frequencies and the trig identity for `cos(w(a + b - c))`.

It reproduces the main result of Nanda et al. (2023), *Progress measures for grokking via mechanistic interpretability*, in about 500 lines of PyTorch with no interpretability library.

![train and test loss and accuracy](figures/grokking.png)

## The setup

```
tokens [a, b, =]          a, b in 0..112, "=" is token 113
   -> embed + position     W_E (114 x 128), W_pos (3 x 128)
   -> attention            4 heads x 32 dims, only the "=" query is computed
   -> MLP                  128 -> 512 ReLU -> 128, at the "=" position
   -> unembed              W_U (128 x 113)
   -> logits for c         trained with cross-entropy against (a + b) mod 113
```

No LayerNorm and no tied weights, so every matrix in the circuit can be read directly.

| | |
|---|---|
| Data | all 12,769 pairs; 30% (3,830) train, 70% (8,939) test, fixed seed |
| Optimiser | full-batch AdamW, lr 1e-3, weight decay 1.0, betas (0.9, 0.98), 10-step warmup |
| Training | 12,000 steps, 1,021 s on an Intel i7-1265U (12 threads), about 0.085 s per step |
| Parameters | 226k |

## What the model learned

The algorithm Nanda et al. found, in short: embed `a` and `b` as `cos(wa), sin(wa)` and `cos(wb), sin(wb)` for a few frequencies `w = 2πk/113`. Attention and the MLP multiply these into `cos(w(a + b))` and `sin(w(a + b))`. The unembedding then reads off `cos(w(a + b - c))` for every output `c`, which peaks exactly at `c = (a + b) mod 113`. Summing over a few frequencies makes the peak sharp.

The analysis checks each piece of that on the trained model. All numbers are from `results.json`.

**The embedding is sparse in the Fourier basis.** At initialisation, `W_E` has about the same norm at every frequency. After training, 93% of its norm (squared) sits in three frequencies: k = 1, 8 and 21.

![embedding in the Fourier basis, before and after](figures/embedding_fourier.png)

The key frequencies are not picked by hand. For each of the 512 MLP neurons, `analyze.py` takes its activation over the full 113 x 113 grid of `(a, b)`, moves it into the 2D Fourier basis and measures how much of its variance one frequency explains. 391 of 512 neurons get at least 85% of their variance from a single frequency, and they cluster on three: 137 on k = 1, 147 on k = 8, 107 on k = 21. No neuron reaches 85% at any other frequency.

![neurons per frequency, and one neuron from each cluster](figures/neurons.png)

**The logits are a sum of three cosines.** A least-squares fit of the centred logits, over all 113³ `(a, b, c)` triples, to `Σ_k α_k cos(w_k(a + b - c))` with just the three key frequencies gives R² = 0.988.

**Those three frequencies are enough, and they are necessary.** Two ablations from the paper:

- *Restricted logits* keep only the part of each logit that varies with `(a, b)` along `cos(w_k(a + b))` and `sin(w_k(a + b))` for the key frequencies, plus its mean. On the test set they still get 100% accuracy, with a loss of 5.5e-8.
- *Excluded logits* remove exactly that part and keep everything else. On the training set the loss goes from 9.4e-8 to 7.8, which is worse than uniform guessing (ln 113 ≈ 4.7).

**Attention is periodic too.** How much the `=` token attends to `a` rather than `b` is itself a periodic function of `(a, b)`. Measured the same way as the neurons, heads 0 and 1 run at k = 21 (95% and 86% of their variance) and heads 2 and 3 at k = 1 (96% and 91%). No head runs at k = 8, so that frequency must come in through the embedding and the MLP alone.

![attention from "=" to a, over every (a, b)](figures/attention.png)

## Grokking is not sudden inside the network

Test accuracy jumps between steps 4,000 and 6,000. The progress measures show the circuit forming long before that, and the weights being cleaned up while it happens. Every point below is one of the 49 checkpoints, measured with the final model's key frequencies.

![progress measures over training](figures/progress_measures.png)

| Step | Train loss | Test loss | Excluded loss (train) | Restricted loss (test) | Σ weights² | Key-frequency share of `W_E` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.75 | 4.74 | 4.75 | 4.74 | 1,398 | 6% |
| 1,000 | 4.2e-6 | 25.8 | 1.0e-3 | 3.38 | 3,492 | 13% |
| 2,000 | 3.3e-7 | 24.3 | 0.035 | 1.95 | 2,872 | 17% |
| 3,000 | 3.0e-7 | 18.2 | 1.35 | 0.86 | 2,582 | 22% |
| 4,000 | 2.6e-7 | 10.3 | 6.87 | 0.093 | 2,310 | 29% |
| 5,000 | 1.9e-7 | 0.62 | 17.8 | 4.9e-6 | 1,823 | 44% |
| 6,000 | 1.2e-7 | 5.7e-5 | 13.9 | 5.6e-8 | 1,228 | 65% |
| 8,000 | 9.9e-8 | 2.1e-7 | 7.93 | 5.6e-8 | 914 | 89% |
| 12,000 | 9.4e-8 | 1.6e-7 | 7.80 | 5.5e-8 | 878 | 93% |

How I read it:

1. **Memorisation, steps 0 to about 1,000.** Train loss collapses. The excluded loss is as low as the train loss (1e-3 at step 1,000), so the model does not need the key frequencies yet: it is memorising. Weight norm grows to its peak.
2. **Circuit formation, about 1,000 to 4,500.** Train accuracy is already 100% and test accuracy creeps from 2% at step 1,000 to 21% at step 4,000. Underneath, the excluded loss climbs from 1e-3 to above 10, meaning the model now depends on the Fourier circuit to fit its own training data. The restricted loss falls from 3.4 to under 0.1, so the circuit alone already generalises. The full model's test loss stays high because the memorised part is still there, adding noise to the logits.
3. **Cleanup, about 4,500 to 7,000.** Weight decay removes the memorised part. Weight norm drops fastest here, and the test loss falls from 4.6 at step 4,500 to 2.6e-7 at step 7,000. The phases line up with the paper. The step counts differ, which I'd expect from a different seed and initialisation.

My reading of phase 2 follows the paper. The measurements show both losses moving, but they don't prove the order is causal. I haven't run the paper's other checks (for example, removing the memorised component on purpose and seeing whether grokking moves earlier).

## Decisions and trade-offs

- **Only the `=` position is computed.** With one layer, positions `a` and `b` only reach the output as keys and values, so the query, the MLP and the unembedding run on the last position alone. On this CPU that cut a full-batch training step from 0.088 s to 0.047 s. `tests/test_basics.py` checks it matches a plain full-sequence forward pass with a causal mask.
- **Loss in float64.** Late in training the train loss is around 1e-7. In float32 the log-softmax loses precision there, and runs can get loss spikes (the "slingshot" effect). The logits go to float64 just for the loss.
- **Denormals flushed to zero.** My first run slowed from 0.055 s per step at step 1,000 to 0.284 s at step 6,000 with nothing else using the CPU. Once the loss is tiny, gradients and Adam's moment estimates fall into the subnormal float range, which x86 CPUs handle very slowly. `torch.set_flush_denormal(True)` keeps the step time flat for the whole run. It changes the numerics slightly, so the step counts here come from the flushed run.
- **Key frequencies found from neurons, not from the embedding.** The embedding also has smaller peaks (k = 16 has norm 2.8). No neuron is explained by k = 16, so I'm not sure what it does. It's 2 x 8, so it might be a harmonic the network uses alongside k = 8, but I haven't checked. Clustering neurons by explained variance, with a threshold of 85% and at least 10 neurons, gives a cleaner set. Both thresholds are flags on `analyze.py`.
- **Checkpoints every 250 steps, analysed afterwards.** The excluded and restricted losses need the final key frequencies, which aren't known during training. 49 checkpoints of about 1 MB each are cheaper than guessing early.

## Run it

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python train.py                # 12,000 steps, about 17 minutes on a laptop CPU, writes runs/p113
python analyze.py --run runs/p113 --figures figures
python -m pytest -q tests
```

In a hurry: `python train.py --steps 7000` takes about 10 minutes. With the default seed, test accuracy passes 99% at step 5,450, so the shorter run still groks, but cleanup is less complete.

`train.py` takes `--p`, `--frac-train`, `--steps`, `--lr`, `--wd` and `--seed`. `analyze.py` works on any run directory `train.py` writes, for any odd `p`. A smaller `p` or a larger training fraction groks sooner.

## Files

| File | What |
|---|---|
| `grokking/model.py` | The transformer, with every weight matrix named |
| `grokking/data.py` | All `(a, b)` pairs and the train/test split |
| `grokking/fourier.py` | Fourier basis on Z_p, per-frequency norms, neuron variance explained, the `a + b` directions |
| `train.py` | Full-batch training, metrics every 50 steps, checkpoints every 250 |
| `analyze.py` | Key frequencies, cosine fit, excluded and restricted losses over all checkpoints, figures |
| `results.json` | Every number in this README, from the 12,000-step run |

## Limitations

- One seed, one modulus, one training fraction. I haven't measured how much the grokking step moves across seeds.
- The progress measures are computed with the final model's key frequencies. A frequency the model used for a while and then dropped would not show up.
- I measured the three phases, not why weight decay prefers the Fourier circuit. The usual explanation is that it reaches the same training loss with a smaller weight norm. That fits the weight-norm curve here, but this repo doesn't test it.
- Results came from a CPU in float32 (float64 for the loss). A GPU run with the same seed will not match step for step.

## References

- Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*. arXiv:2201.02177
- Nanda, Chan, Lieberum, Smith and Steinhardt (2023), *Progress measures for grokking via mechanistic interpretability*. ICLR 2023, arXiv:2301.05217
- Thilak et al. (2022), *The Slingshot Mechanism*. arXiv:2206.04817
