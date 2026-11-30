# alphazero-chess-jax
AlphaZero style chess engine built from scratch in JAX, with `mctx`, `pgx`, `optax` and `flax.nnx`. Trained first on Leela Chess Zero self-play data with supervised learning, then Gumbel self-play reinforcement learning. Inference runs fully on GPU (search + network calls). MCTS search during inference time is PUCT based.

**ELO Rating: 2891 ± 54 CCRL Blitz-equivalent (BayesElo 2877, Ordo 2902 ± 68)**, inference tested on an NVIDIA T4 GPU

**Challenge the bot here:** https://lichess.org/@/az-jax-bot (only accepts blitz challenges due to scarce GPU compute, takes 1-3mins to accept; rating on Lichess may not be representative of true strength)

## Results & Testing Methodology

The final version of the engine played **160 head-to-head games** against 2 other chess engines (80 per opponent) in a similar rating band, parallely, on 2x NVIDIA T4s:

1. Engine vs **Blunder v7.4.0** (2520 CCRL Blitz rated) on 1st GPU -> **Score: 69.5/80 -> +328 ± 81 elo**

2. Engine vs **Blunder v8.5.5** (2662 CCRL Blitz rated) on 2nd GPU -> **Score: 65.5/80 -> +262 ± 71 elo**

**Pooled estimate: 2891 ± 54**

- CCRL Blitz time control for opponents scaled by Stockfish 10 nps (nodes/second) benchmark to stay equivalent to CCRL alowed CPU (Intel i7-4770K)
- Both engines used openings from opening book for first 8 moves (allowed by CCRL)
- Engine running parallely on 2x NVIDIA T4, opponents on CPU, each pinned to its own core
- Elo from the match score via the logistic formula, with ± one standard error computed over opening pairs and the two anchor results pooled by inverse-variance weighting

_Note: All ELO figures are estimates. Blunder is a traditional chess engine written in Go, and is on the CCRL list._

### Improvement History

1. After only supervised learning on lc0 self-play data: ~1800 elo against Rustic Alpha 2 (1720 CCRL Blitz rated) and Rustic Alpha 3 (1792 CCRL Blitz rated)
2. After Gumbel self-play reinforcement learning, and with Gumbel search at inference: ~1938 elo against Rustic anchors
3. After search switched to being PUCT based (as from vanilla AlphaZero) for inference: 2891 ± 54 elo

## Repository Overview

| File | Contents |
|---|---|
| `az_uci.py` | UCI engine with both searches (PUCT and Gumbel) |
| `match.py` | Timed paired-opening matches with Elo ± standard error |
| `notebooks/lc0-extract.ipynb` | Builds supervised learning data from Lc0 test80 data |
| `notebooks/alphazero-chess-jax.ipynb` | Supervised learning training notebook |
| `notebooks/az-chess-rl.ipynb` | Self-play reinforcement learning training notebook |
| `notebooks/ccrl-test.ipynb` | CCRL-calibrated match |
| `notebooks/doubling-testing.ipynb` | Search-scaling test (2048 vs 1024 sims) |

## Setup Details

### Hardware

**Training:** 8x Google TPU v5e

**Inference:** 1x NVIDIA T4 GPU

### Network

The network is a **Squeeze-excitation ResNet** (inspired by Leela Chess Zero) with bottleneck blocks, 384 channels, 128-channel bottleneck blocks, 20 blocks, 8.14M parameters. LayerNorm instead of BatchNorm, as BatchNorm's running statistics don't work inside the search's jit compiled recurrent function. It has 3 output heads: policy head (73 move planes x 64 squares = 4672 possible actions), win/draw/loss value head and moves-left head. A hybrid training setup was used to train the network: first, supervised learning, then continuing with reinforcement learning, since training _tabula rasa_ with pure RL is very compute intensive, and time consuming. 

This network was pitted against 3 other network configurations (tested with supervised learning):

| Net      | Backbone (CH/BOT/blocks)   | Params | Train step | Policy loss | Top-1 | Value acc | Value gap |
|----------|----------------------------|-------:|-----------:|--------------:|--------:|------------:|------------:|
| base     | 384/128/20 bottleneck      |  8.14M |      30 ms |        2.2650 |   0.411 |   **0.741** |  **+0.121** |
| wide     | 384/256/16 bottleneck      | 15.59M |      67 ms |    **2.2550** |   0.414 |       0.726 |      +0.135 |
| leela10  | 256/256/10 Leela-style     | 13.25M |      21 ms |        2.2750 |   0.412 |       0.719 |      +0.141 |
| leela12  | 256/256/12 Leela-style     | 15.66M |      25 ms |        2.2603 | **0.418** |     0.726 |      +0.140 |

As visible above, the 384/128/20 turned out to be the best compromise.

### Supervised Learning

Supervised learning was first conducted on ~106M positions from lc0's test80 self-play data. This data was extracted from the publicly available self-play tarballs from lc0's website. Refer to `lc0-extract.ipynb`. Policy target was Lc0's top-64 visit distribution, remapped to pgx actions. Value target was a mix of game outcomes and lc0's search value. Supervised learning consumes 131k positions per iteration at replay ratio 4.

### Reinforcement Learning

Reinforcement learning was conducted on top of the supervised learning net, with Gumbel self-play, with 32 simulations and 16 considered moves. 25% of each batch of training data is Leela data, to keep it from getting worse in any way during RL. A self-play replay ratio of 2 was used. Also used an automatic, periodic guard match against the frozen supervised learning net and rollback to the earlier weights if RL made it worse. In total 118 RL iterations were completed, however iteration 87 was the best of them all, and is the final choice for the weights. Reinforcement learning generates 262k self-play positions per iteration at replay ratio 2, with 25% Leela anchoring.

### Search

The engine uses regular PUCT based search during inference with virtual loss leaf batching to increase throughput (nodes/second), with 16 leaves per network call. The search runs entirely on the GPU as one jit compiled JAX loop. It also uses FPU (first play urgency) reduction inspired by lc0. fp16 inference is used to maximize throughput on the NVIDIA T4, as it has Tensor cores. `mctx` Gumbel search is also available, plus a custom batched version to maximize throughput on GPU. The latency gain, throughput and strength gain were measured when simulation counts were doubled, to decide on optimal sim counts for inference. Refer to `doubling-testing.ipynb` for more info.

## Lessons & Findings

- A self-play replay ratio of 4.0 forced the policy onto 1. c4. 2.0 was stable. Supervised learning can use 4.0 since there's no RL loop
- A Leela-style 12x256 net trained on more data didn't beat the 8M params bottleneck net
- Gumbel search doesn't seem to scale well with higher simulation counts. Switching to batched PUCT search for inference made the biggest strength jump, due to the 2.89x throughput increase across a 100-game 2048 vs 1024 sim counts doubling test, cutting runtime by 65.4% vs batch 16 Gumbel search
- Syzygy endgame tablebases were tried and dropped, due to implementation bugs and difficulties. It actually reduced strength, due to the way the UCI engine handled drawn endgames. Solving this edge case was far too complicated
- During CCRL elo estimation, it was found that the anchors were starved of CPU. To test fairly, the anchors were then pinned to a core each of their own
- The optimal training-to-inference setup for scarce compute, as it was with this project seems to be a hybrid supervised plus reinforcement learning setup, with Gumbel search during self-play reinforcement learning to still make low simulation counts usable, but PUCT search during inference to maximize throughput of nodes search, and thus improve strength

## Usage

### Install

```bash
pip install -r requirements.txt
```

`requirements.txt` installs CPU JAX. For a GPU, install `jax[cuda12]==0.10.2` For TPU, use `jax[tpu]==0.10.2`.

### Run the engine

`az_uci.py` is a standard UCI engine, so it works in any chess GUI (Cute Chess, Arena, BanksiaGUI) or with any UCI tool. This is the configuration used for the CCRL test:

```bash
python az_uci.py --net net_it00087.npz --search puct --fp16 --batched --batch-size 16 \
    --ladder 1,64,128,256,384,512,768,1024,1536,2048,3072,4096,6144,8192
```

`arch.json` must sit next to the `.npz` file, or be passed with `--arch`.

| Flag | Meaning |
|---|---|
| `--search puct\|gumbel` | Tree search: batched PUCT (default for play) or Gumbel search |
| `--batched` | PUCT: specify batch size for batched PUCT. Gumbel: search candidate moves in parallel |
| `--batch-size` | Leaves per network call for batched PUCT |
| `--fp16` | Run the convolutions in half precision |
| `--ladder` | Simulation counts to compile and time. The time manager automatically picks the largest that fits the move's time budget |
| `--cache DIR` | Persistent XLA compilation cache, so restarts skip compiling |

The engine needs around 1 minute to warm up before it answers `readyok`.

### Run a match

`match.py` plays timed games between two UCI engines. Each opening is played twice, once with each engine as white, and the elo difference is reported ± one standard error over opening pairs:

```bash
python match.py --a "python az_uci.py --net net_it00087.npz --search puct --fp16 --batched" --a-name AZ \
    --b ./stockfish --b-name SF --b-opt Threads=1 \
    --tc 120+1 --pairs 40 --book 8moves_v3.pgn --book-plies 16 --pgn games.pgn
```

`--tc-b` gives engine B its own time control, which the CCRL test uses for CPU-speed scaling.

### Notebooks

The notebooks were run on Kaggle and default to Kaggle's paths. To run them elsewhere, set:

```bash
export AZ_INPUT_DIR=/path/to/inputs    # datasets and nets
export AZ_WORK_DIR=/path/to/outputs    # checkpoints, exports, logs
```

The pipeline order is: `lc0-extract` (datasets A and B) → `alphazero-chess-jax` (supervised learning) → `az-chess-rl` (self-play reinforcement learning) → `ccrl-test` / `doubling-testing` (evaluation).

## Limitations

- The engine uses a GPU while the CCRL opponents are CPU based engines, so the estimated CCRL Blitz rating is tied to the hardware it was tested on, ie an NVIDIA T4 GPU
- 160 games in the CCRL test gives 54 elo of uncertainty
- CCRL ratings are not comparable with human ratings
- The search cannot think on the opponent's time, and there are no tablebases

## Future Steps

- The strength can be further improved perhaps through re-writing the search in C/C++/Go and shifting it to run on the CPU, to work around the overheads of running search on GPUs, as GPUs are bad at sequential work
- Further strength increases can be pursued by using larger networks and more compute, with longer self-play reinforcement learning and more data

## Acknowledgements, References & Attributions

The AlphaZero paper (Silver et al. 2017) and the Gumbel MuZero paper (Danihelka et al., ICLR 2022) were used as reference to build this project. Many thanks for the incredible work done by Google DeepMind's research team.

**Libraries and tools used:** Leela Chess Zero for the supervised learning training data, `pgx`, `mctx`, `optax`, `flax.nnx`, Blunder and Stockfish

Trained on Leela Chess Zero training data (test80), made available by the LCZero project under the Open Database License 1.0; individual contents under the Database Contents License 1.0.
