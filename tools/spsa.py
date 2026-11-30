#!/usr/bin/env python3
"""SPSA tuner for Endgame's search constants (the spin options in `uci`, e.g. RfpMargin).

Each iteration nudges every parameter randomly up or down by its current step size, plays one
opening with both colours between the "plus" and the "minus" settings (the same binary), and
moves the parameters towards whichever side scored better. This is the same scheme fishtest
uses (step c_k = c / k^0.101, learning rate a_k = a / (A + k)^0.602).

    python tools/spsa.py ./target/release/endgame --iterations 3000 --workers 2

Tune with the network you are going to ship, since the margins depend on its evaluation scale.
Results are written to --out (default spsa.log) as the run goes; at the end the script prints
the tuned values as `--new-opt` arguments, so you can confirm them with an SPRT run:

    python tools/sprt.py ENGINE ENGINE --new-opt RfpMargin=91 --new-opt FutBase=84 ...

If it passes, copy the values into `TUNABLES` in src/search.rs and rebuild.

Rough budget: one iteration is two games, about 6-10 s at 40 ms per move. SPSA needs a few
thousand iterations to move ten parameters meaningfully, so expect several hours; a shorter
--movetime (e.g. 20) is faster but tunes for faster games. Needs only the Python standard
library. The engine must support the non-standard `status` and `genopening` commands (all
builds from this repo do).
"""
import argparse
import concurrent.futures as cf
import math
import random
import subprocess
import threading
import time

# Final step size (c_end) per parameter, in the parameter's own units. Roughly "a change you
# would expect to be worth a couple of Elo". Parameters not listed here are not tuned.
C_END = {
    "RfpMargin": 8,
    "RfpDepth": 1,
    "FutBase": 10,
    "FutMargin": 8,
    "FutDepth": 1,
    "LmpBase": 1,
    "AspDelta": 3,
    "SeMargin": 1,
    "LmrBase": 10,
    "LmrDiv": 15,
    "SeeQuiet": 8,
    "SeeNoisy": 10,
    "HistPrune": 256,
    "HistLmr": 1000,
    "NmpDiv": 20,
    "QsFutility": 20,
}

ap = argparse.ArgumentParser(description="SPSA tuner for Endgame's search constants")
ap.add_argument("engine")
ap.add_argument("--iterations", type=int, default=3000, help="game pairs to play")
ap.add_argument("--workers", type=int, default=2, help="game pairs played in parallel (<= CPU cores)")
ap.add_argument("--movetime", type=int, default=40, help="ms per move")
ap.add_argument("--hash", type=int, default=16)
ap.add_argument("--r-end", type=float, default=0.002, help="final learning rate (fishtest default)")
ap.add_argument("--params", default=",".join(C_END), help="comma-separated parameters to tune")
ap.add_argument("--opening-plies", type=int, default=8)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--opt", action="append", default=[], metavar="NAME=VALUE",
                help="extra UCI option for both sides (repeatable), e.g. EvalFile=net.nnue")
ap.add_argument("--start", action="append", default=[], metavar="NAME=VALUE",
                help="start a parameter from this value instead of the engine default (repeatable)")
ap.add_argument("--out", default="spsa.log")
args = ap.parse_args()

MAX_PLIES = 300
WIN_CP, WIN_COUNT = 900, 4


class Engine:
    def __init__(self, options):
        self.p = subprocess.Popen(
            [args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
        self.send("uci")
        self.uci_lines = self.read_until("uciok")
        self.send(f"setoption name Hash value {args.hash}")
        for name, value in options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.read_until("readyok")

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read_until(self, prefix):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine died")
            if line.startswith("info string") and ("could not" in line or "error" in line):
                raise RuntimeError(line.strip())
            lines.append(line.strip())
            if line.startswith(prefix):
                return lines

    @staticmethod
    def position(moves):
        return "position startpos" + (" moves " + " ".join(moves) if moves else "")

    def status(self, moves):
        self.send(self.position(moves))
        self.send("status")
        return self.read_until("status")[-1].split()[1]

    def best_move(self, moves):
        self.send(self.position(moves))
        self.send(f"go movetime {args.movetime}")
        score = None
        for line in self.read_until("bestmove"):
            if line.startswith("info ") and " score " in line:
                t = line.split()
                k = t.index("score")
                if t[k + 1] == "cp":
                    score = int(t[k + 2])
                elif t[k + 1] == "mate":
                    score = 30000 if int(t[k + 2]) > 0 else -30000
        return line.split()[1], score

    def opening(self, seed):
        self.send(f"genopening {args.opening_plies} {seed}")
        return self.read_until("opening")[-1].split()[1:]

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def extra_opts():
    out = []
    for o in args.opt:
        name, _, value = o.partition("=")
        out.append((name, value))
    return out


def read_spin_options():
    """{name: (default, min, max)} for every spin option except Hash."""
    e = Engine(extra_opts())
    spins = {}
    for line in e.uci_lines:
        t = line.split()
        if len(t) >= 11 and t[0] == "option" and t[1] == "name" and t[3] == "type" and t[4] == "spin":
            name = t[2]
            if name.lower() != "hash":
                spins[name] = (int(t[6]), int(t[8]), int(t[10]))
    e.close()
    return spins


def play_game(plus_opts, minus_opts, opening, plus_white):
    """Score of the plus side: 1, 0.5 or 0."""
    plus, minus = Engine(extra_opts() + plus_opts), Engine(extra_opts() + minus_opts)
    white, black = (plus, minus) if plus_white else (minus, plus)
    moves = list(opening)
    big, big_sign = 0, 0
    try:
        for _ in range(MAX_PLIES):
            white_to_move = len(moves) % 2 == 0
            status = plus.status(moves)
            if status == "checkmate":
                white_won = not white_to_move
                return 1.0 if white_won == plus_white else 0.0
            if status != "ongoing":
                return 0.5
            eng = white if white_to_move else black
            mv, score = eng.best_move(moves)
            if mv == "0000":
                return 0.5
            moves.append(mv)
            if score is not None and abs(score) >= WIN_CP:
                sign = (1 if score > 0 else -1) * (1 if white_to_move else -1)
                big = big + 1 if sign == big_sign else 1
                big_sign = sign
                if big >= WIN_COUNT:
                    return 1.0 if (sign > 0) == plus_white else 0.0
            else:
                big, big_sign = 0, 0
    finally:
        plus.close()
        minus.close()
    return 0.5


spins = read_spin_options()
names = [n for n in args.params.split(",") if n]
for n in names:
    if n not in spins:
        raise SystemExit(f"engine has no spin option {n} (it has: {', '.join(spins)})")
    if n not in C_END:
        raise SystemExit(f"no step size for {n}: add it to C_END in this script")

N = args.iterations
A = 0.1 * N
ALPHA, GAMMA = 0.602, 0.101
theta = {n: float(spins[n][0]) for n in names}
for s in args.start:
    name, _, value = s.partition("=")
    if name not in theta:
        raise SystemExit(f"--start {name}: not a tuned parameter")
    theta[name] = float(value)
lo = {n: spins[n][1] for n in names}
hi = {n: spins[n][2] for n in names}
a_coef = {n: args.r_end * C_END[n] ** 2 * (A + N) ** ALPHA for n in names}

lock = threading.Lock()
iteration = 0
total_score = 0.0  # sum over pairs of (plus score - minus score)
t0 = time.time()
log = open(args.out, "w")


def emit(msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


def current():
    return " ".join(f"{n}={theta[n]:.1f}" for n in names)


def run_iteration(k):
    global iteration, total_score
    rng = random.Random(args.seed * 1_000_003 + k)
    with lock:
        ck = {n: C_END[n] * N**GAMMA / k**GAMMA for n in names}
        delta = {n: rng.choice((-1, 1)) for n in names}
        plus = {n: min(max(theta[n] + ck[n] * delta[n], lo[n]), hi[n]) for n in names}
        minus = {n: min(max(theta[n] - ck[n] * delta[n], lo[n]), hi[n]) for n in names}
    plus_opts = [(n, round(v)) for n, v in plus.items()]
    minus_opts = [(n, round(v)) for n, v in minus.items()]

    probe = Engine(extra_opts())
    try:
        opening = probe.opening(args.seed * 100003 + k)
    finally:
        probe.close()
    result = 0.0
    for plus_white in (True, False):
        s = play_game(plus_opts, minus_opts, opening, plus_white)
        result += s - (1 - s)  # plus score minus minus score: +1, 0 or -1 per game

    with lock:
        for n in names:
            ak = a_coef[n] / (A + k) ** ALPHA
            rk = ak / ck[n] ** 2
            theta[n] = min(max(theta[n] + rk * ck[n] * result * delta[n], lo[n]), hi[n])
        iteration += 1
        total_score += result
        if iteration % 10 == 0 or iteration == N:
            rate = (time.time() - t0) / iteration
            emit(f"iter {iteration:>5}/{N}  {current()}  ({rate:.1f}s/iter, ~{rate * (N - iteration) / 60:.0f} min left)")


emit(f"SPSA {args.engine}  {N} iterations  movetime {args.movetime}ms  workers {args.workers}")
emit(f"start  {current()}")
with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
    for f in [ex.submit(run_iteration, k) for k in range(1, N + 1)]:
        f.result()

emit(f"final  {current()}")
changed = [(n, round(theta[n])) for n in names if round(theta[n]) != spins[n][0]]
if changed:
    emit("verify with:")
    emit("  python tools/sprt.py ENGINE ENGINE " + " ".join(f"--new-opt {n}={v}" for n, v in changed))
else:
    emit("no parameter moved away from its default")
