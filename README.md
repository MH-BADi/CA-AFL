# CA-AFL: Channel-Aware Agnostic Federated Learning

TensorFlow code for the paper

> M. Badi, C. Ben Issaid, A. Elgabli, and M. Bennis, "Balancing Energy Efficiency and Distributional Robustness in Over-the-Air Federated Learning," *IEEE International Conference on Machine Learning for Communication and Networking (ICMLCN)*, Stockholm, 2024, pp. 195–200. [[DOI]](https://doi.org/10.1109/ICMLCN59089.2024.10624815) [[arXiv]](https://arxiv.org/abs/2312.14638)

## The problem

Standard federated learning minimizes the average loss, so clients with unusual data can end up with a poor model. Distributionally robust training protects these clients, but it selects clients without looking at their wireless channels, and a client with a weak channel needs much more energy to upload its model.

CA-AFL trains a model that is robust across clients while saving upload energy.

## The idea

The robust objective is a min-max problem over the model `w` and the client weights `λ`:

```
min_w  max_λ  Σ_i λ_i f_i(w)
```

In each round, clients are sampled with a probability that combines robustness (`λ_i`) and channel quality (`|h_i|`):

```
ρ_i  =  λ_i |h_i|^C  /  Σ_j λ_j |h_j|^C
```

With `C = 0` the channel is ignored, which gives agnostic federated learning (AFL). A larger `C` prefers clients with strong channels and saves energy.

## Files

| File | Contents |
|---|---|
| `train.py` | **Start here.** Training loop: client selection, local training, averaging and the `λ` update |
| `common.py` | Projection of `λ`, wireless channel, model, client and server classes |
| `plot_results.py` | Figures and summary table |

## Setup

```bash
pip install -r requirements.txt
```

Fashion-MNIST is downloaded automatically on the first run. No GPU is needed.

## Reproduce the experiments

```bash
python train.py --method fedavg
python train.py --method afl
python train.py --method ca_afl --C 2
python train.py --method ca_afl --C 8
python plot_results.py
```

Each command trains 5 independent runs of 500 rounds with seeds 1 to 5. Results and the exact settings, including package versions, are saved in `results/`, and figures in `figures/`.

Quick test: `python train.py --method ca_afl --C 8 --reps 1 --R 5`

| Setting | Value |
|---|---|
| Data | Fashion-MNIST, sorted by label and split into 100 shards, one per client |
| Model | Logistic regression (7,850 parameters) |
| Clients / sampled per round | 100 / 40 |
| Batch size, local iterations | 50, 1 |
| Learning rate | 0.1, multiplied by 0.98 every 10 rounds (about 0.998 per round) |
| Ascent step size | 8e-3 |
| Channel | Rayleigh fading, redrawn every round, one subcarrier |
| Scaling factor, symbol period | 0.5 mW, 1 ms |



## Implementation notes

The code keeps the implementation used for the paper:

- **`λ` update:** clients report their batch error rate rather than the cross-entropy loss, and the step is scaled by `N/K` because only `K` of the `N` clients report.
- **Projection:** `λ` is shifted and clipped, then kept above 1e-5. This approximates the exact Euclidean projection, so `λ` can sum to slightly more than one. The sampling probabilities are always normalized.
- **Channel:** the average channel gain is `E|h|² = 4`. This sets the scale of the energy axis for all methods. Sampled clients with `|h| < 0.05` do not transmit.
- **Receiver noise:** aggregation is performed at high SNR regime.
- **Evaluation:** each client is tested on the test images of its own class, so the worst client corresponds to the worst class.


## Citation

```bibtex
@inproceedings{badi2024balancing,
  author    = {Badi, Mohamed and Ben Issaid, Chaouki and Elgabli, Anis and Bennis, Mehdi},
  title     = {Balancing Energy Efficiency and Distributional Robustness in Over-the-Air Federated Learning},
  booktitle = {IEEE International Conference on Machine Learning for Communication and Networking (ICMLCN)},
  pages     = {195--200},
  year      = {2024},
  doi       = {10.1109/ICMLCN59089.2024.10624815}
}
```


