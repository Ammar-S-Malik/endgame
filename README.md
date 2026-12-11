# Endgame

[![ci](https://github.com/Ammar-S-Malik/endgame/actions/workflows/ci.yml/badge.svg)](https://github.com/Ammar-S-Malik/endgame/actions/workflows/ci.yml)

A UCI chess engine written from scratch in Rust, with no external dependencies, including its own
NNUE evaluation network, trained from the engine's self-play games. The network trainer is a
separate tool (`trainer/`, PyTorch on a GPU); the engine does not depend on it.

Works with any UCI-compatible GUI (Arena, Cute Chess, Banksia, Lichess-bot, ...).

## Build and run

```sh
cargo build --release
./target/release/endgame            # speaks UCI on stdin/stdout
./target/release/endgame bench 8    # fixed-depth benchmark (nodes + nps)
./target/release/endgame perft 5    # move-generator node count
cargo test --release                # correctness tests
```

UCI options: `Hash` (MB), `UseNNUE` (default true; false uses the handcrafted evaluation),
`EvalFile` (load a different network file), the search switches `Improving`, `ContHist` and
`Singular`, and the tunable search constants (`RfpMargin`, `FutBase`, ... see below).

## What's implemented

- **Board:** bitboards + mailbox, FEN in/out, incremental Zobrist hashing, make/undo, null move
- **Move generation:** full legal chess (castling, en passant, promotions), verified with
  perft against six standard reference positions (up to ~4.9M nodes)
- **Search:** iterative deepening, negamax alpha-beta with principal variation search,
  aspiration windows, mate distance pruning, quiescence search (hash table probes, check
  evasions, SEE and delta pruning), adaptive null-move pruning, late move reductions adjusted
  by history, reverse futility / futility / late-move / history / SEE pruning, internal
  iterative reduction, check and singular extensions, repetition and 50-move draw detection
- **Eval correction:** pawn-structure and non-pawn correction histories adjust the static
  eval towards what the search found; hash-table scores refine it further for pruning
- **Time management:** the time budget shrinks when the best move is stable and took most of
  the nodes, and grows when it keeps changing
- **Transposition table:** Zobrist-keyed hash table (configurable via the UCI `Hash` option)
  with exact/lower/upper bounds, mate-score adjustment and best-move ordering
- **Move ordering:** hash move, SEE-sorted captures (MVV + capture history), killer moves,
  counter moves, quiet history plus 1- and 2-ply continuation history, with maluses for moves
  that failed to cut off
- **Evaluation (NNUE):** an (768 x 8 king buckets) -> 256 (x2 perspectives) -> 1 network with
  squared clipped ReLU (SCReLU), horizontally mirrored king buckets, 8 output heads chosen by
  piece count, and integer (i16) inference. Older clipped-ReLU / unmirrored networks still load.
  The hidden layer is updated incrementally in make/undo in a single fused pass, and when a king
  changes bucket it is rebuilt through a refresh cache that only re-applies the pieces that
  changed since that bucket was last used. The
  network is embedded in the binary (`net/endgame-v3.nnue`). A handcrafted evaluation (material +
  piece-square tables, tapered king) remains as a fallback.
- **UCI:** `position`, `go` (depth / nodes / movetime / wtime+btime+inc / infinite), `stop`, time management

## Playing on Lichess

Endgame can play rated games on Lichess as a bot account, through
[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot), which `lichess/bot.py` installs
and runs for you. You need git, cargo and Python 3.11 or newer.

1. **Create a new Lichess account for the bot.** Upgrading to a bot account is permanent, and only
   works on an account that has never played a game, so don't use your personal one.
2. **Create an API token** while logged in as the bot: <https://lichess.org/account/oauth/token/create>,
   with the *Play games with the bot API* (`bot:play`) scope.
3. **Set up, upgrade the account (once), and run:**

   ```sh
   python lichess/bot.py setup             # build the engine, fetch lichess-bot, write lichess/config.yml
   export LICHESS_BOT_TOKEN=lip_...        # PowerShell: $env:LICHESS_BOT_TOKEN = "lip_..."
   python lichess/bot.py upgrade           # one time: make the account a BOT account
   python lichess/bot.py run               # play; Ctrl-C finishes current games, then quits
   ```

Once it's running, the bot challenges other bots to rated games (1, 3 or 5 minutes plus a 1-3
second increment, opponents within 300 rating points) whenever it has been idle for 15 minutes
(Lichess caps bots at 100 games a day against other bots), so its rating builds up on its own;
it's provisional for roughly the first 20-30 games. It also
accepts challenges, standard chess from bullet to classical, from humans and other bots; challenge
it from your own account with `https://lichess.org/?user=BOTNAME#friend`. Set
`matchmaking: allow_matchmaking: false` in `lichess/config.yml` to only accept challenges.
On macOS `run` keeps the Mac awake (via `caffeinate`) while the bot is online.

Settings live in `lichess/config.yml`, which git ignores and `setup` doesn't overwrite.
The template is `lichess/config.template.yml`. Useful options: `move_overhead` (raise it if the
bot loses on time), `challenge: concurrency` (games at once; one per CPU core), `uci_options:
Hash`, and `pgn_directory` (game records, saved under `lichess/lichess-bot/game_records/`).
Opening books and online tablebases are off, so every move is Endgame's own. The token is only
read from the environment, never written to a file. Run `python lichess/bot.py setup` again to
rebuild the engine and update lichess-bot.

## Training your own network

Training has two parts. Data generation is part of the engine's code and has no dependencies.
The trainer is a separate tool that runs on a GPU.

```sh
# 1. Self-play data: node-limited games, one "fen;score;result" line per quiet position
./target/release/datagen --games 100000 --nodes 5000 --threads 2 --net net/endgame-v3.nnue --out round1
# 2. Train on the GPU (separate tool, see below) and export
python trainer/train.py --data "round1.*.txt" --out net.nnue --hidden 256
# 3. Try it
#    setoption name EvalFile value net.nnue
```

`datagen --nodes N` stops each search once N nodes have been searched (an iteration still
running at 8N is aborted); `--depth D` searches to a fixed depth instead. Node limits search
deeper in simple positions and keep each move's cost steady, which makes better labels than a
shallow fixed depth. `datagen --net` plays the games with a given network, so each round of data
can come from the previous network; without `--net` it uses the handcrafted evaluation.

`--hidden` must equal `H` in `src/nnue.rs` (currently 256). To ship a new network, replace
`net/endgame-v3.nnue` with it and rebuild. To change the network size, change `H`, retrain with
the new `--hidden` and replace the file; `python tools/resize_net.py OLD NEW --hidden N` widens an
existing network with zero units (same evaluation) as a placeholder so the engine builds before
the new network is trained. The current `net/endgame-v3.nnue` is such a placeholder, made from
the 64-unit `net/endgame-v2.nnue`, until a 256-unit network has been trained.

### Training rounds

A reasonable loop, each step checked with `tools/sprt.py` before moving on:

1. Generate data with the current best network: `datagen --nodes 5000 --net BEST` (aim for
   50-100M+ positions in total; more is better for a 256-unit network).
2. Train from scratch (no `--init`) with `--hidden 256` on the new data plus earlier rounds.
   Try a couple of `--lambda` values (e.g. 0.5, 0.75 and 1.0) and keep the best:
   `python tools/sprt.py ENGINE ENGINE --new-opt EvalFile=net_l05.nnue --old-opt EvalFile=net_l075.nnue`.
3. Make the winner `net/endgame-v3.nnue`, rebuild, retune the search (below), repeat.

### The GPU trainer (separate tool)

`trainer/train.py` is not part of the engine and is the only thing in this repository with
dependencies: Python 3, NumPy and PyTorch.

```sh
pip install numpy
# PyTorch needs a CUDA build to use an NVIDIA GPU; see trainer/requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
python trainer/train.py --data "data.*.txt" --out net.nnue --hidden 64 --epochs 30
```

It trains the same model with the same loss as the CPU trainer (Adam, mean squared error against
a blend of search score and game result) and writes the same file format. The first run converts
each text file to a binary cache next to it (`<file>.bin`); later runs reuse it. After training it
evaluates the exported integer network exactly as the engine does and reports its loss next to the
float model's. It prints which device it is using; without a CUDA GPU it falls back to the CPU.

### The CPU trainer (no dependencies)

The original trainer is still in the repository for machines without a GPU:

```sh
./target/release/trainer --data data.0.txt,data.1.txt --out net.nnue --epochs 30
```

## Testing

- Perft matches published node counts for startpos, Kiwipete and positions 3-6
- Random playouts check that the incremental hash and the incremental evaluation always equal a
  from-scratch recompute, and that undoing every move restores the exact starting position
- NNUE accumulators are checked against a full refresh after every move and undo in random games,
  and the embedded network and file format are validated
- Tactical tests: mate in one, mate score reporting, winning material, avoiding stalemate
- A self-play game over UCI where every move is validated by the opposing engine

### Strength testing

`tools/sprt.py` plays two builds against each other over UCI on random balanced openings (each
played with both colors) and stops with a sequential probability ratio test (SPRT) once the result
is statistically settled. Every search change and the network were accepted only after passing it.

```sh
python3 tools/sprt.py NEW_BIN OLD_BIN --movetime 40 --elo0 0 --elo1 15
python3 tools/sprt.py ./endgame ./endgame --old-opt UseNNUE=false --opening-kind endgame
```

## Results

All results are self-play matches at 40 ms per move on a 2-core machine (so they compare versions
of this engine with each other and are not an absolute rating):

| Change | Elo vs. previous version | Games |
|---|---|---|
| Incremental eval + transposition table + PVS | about +147 | 40 |
| Late move reductions | about +123 (95% CI +74 to +178) | 147 |
| Reverse futility, futility and late-move pruning | about +53 (+24 to +84) | 381 |
| SEE, internal iterative reduction, aspiration windows | about +82 (+43 to +122) | 212 |
| NNUE vs. handcrafted evaluation, normal openings | about +41 (+15 to +67) | 592 |
| NNUE vs. handcrafted evaluation, endgame starts | about +58 (+22 to +94) | 213 |

Overall, the current build beats the version from before these changes (transposition table,
incremental eval, no reductions or pruning, handcrafted evaluation) by about +182 Elo
(+143 to +225, 300 games). Elo gains do not add up exactly, which is why this is below the sum.

The first network (v1, 64 hidden units, used for the NNUE rows above) was trained on 3.28 million positions from 40,000 self-play games at depth 6
(about 45 minutes of generation, 92 seconds of training). More data, a larger network and
repeated rounds of self-play training are the obvious ways to make it stronger.

## Network format, search options and builds

- Network files are format v3 (magic `ENN3`): the v2 layout plus a flags field saying whether
  the network uses SCReLU and mirrored king buckets. The engine also reads v2 files (`ENN2`,
  clipped ReLU, unmirrored). `trainer/train.py` writes v3 and by default trains SCReLU with
  mirrored buckets; `--activation crelu --layout plain` trains the old design. Old v1 files
  (`ENNU`) are converted with `python tools/convert_net.py old.nnue new.nnue`.
- The trainer's validation set is a random sample of all the data (fixed by `--seed`), so the
  validation loss of different runs on the same data can be compared.
- The CPU trainer (`src/bin/trainer.rs`) only supports the v1 layout and was moved to
  `tools/legacy/trainer.rs.old`; use `trainer/train.py`.
- Tunable search constants, exposed as UCI spin options and listed in `TUNABLES` in
  `src/search.rs`: `RfpMargin`, `RfpDepth`, `FutBase`, `FutMargin`, `FutDepth`, `LmpBase`,
  `AspDelta`, `SeMargin`, `LmrBase`, `LmrDiv`. The margins are in centipawns and were set while
  the engine used its handcrafted evaluation, so retune them for each new network with
  `python tools/spsa.py ENGINE --iterations 3000`, confirm the result with the `sprt.py`
  command it prints, then copy the values into `TUNABLES` as the new defaults.
- Search features switchable through UCI options, all on by default (each passed SPRT): `Improving`, `ContHist`
  (counter-move + continuation history) and `Singular` (singular extensions). Test against the
  baseline with the same binary, e.g. `python tools/sprt.py ENGINE ENGINE --old-opt Singular=false`.
- `.cargo/config.toml` builds for the local CPU (`target-cpu=native`); delete it for a portable binary.
