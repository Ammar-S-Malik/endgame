//! Search: iterative deepening, negamax alpha-beta (PVS), quiescence search with check
//! evasions, null-move pruning, check and singular extensions, and move ordering from the hash
//! move, SEE, killers, counter moves and several history tables (quiet, capture and 1- and
//! 2-ply continuation history). The static evaluation is adjusted by correction histories that
//! learn how far the evaluation of a pawn structure / piece placement tends to be from what the
//! search finds.

use crate::board::Board;
use crate::eval::{evaluate, VALUE};
use crate::movegen::{generate, legal_moves};
use crate::tt::{TranspositionTable, FLAG_EXACT, FLAG_LOWER, FLAG_UPPER};
use crate::types::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const INF: i32 = 32_000;
pub const MATE: i32 = 31_000;
pub const MAX_PLY: usize = 128;
const MATE_BOUND: i32 = MATE - MAX_PLY as i32;
/// Marker in `Searcher::prev` for "no previous move" (root, after a null move).
const NO_PREV: usize = usize::MAX;
/// Number of (piece, square) combinations: 12 piece codes * 64 squares.
const PT_SQ: usize = 768;

/// History tables saturate at +-HIST_MAX (the "gravity" update keeps them inside it).
const HIST_MAX: i32 = 16_384;
/// Correction history: entries per table (power of two), fixed-point scale and limit.
const CORR_SIZE: usize = 16_384;
const CORR_BITS: u32 = 14;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 32;
/// Most quiet / capture moves remembered per node for history maluses.
const MAX_TRIED: usize = 64;

/// Search features that can be switched on and off through UCI check options (all on by
/// default; each passed SPRT), so any of them can be tested against the baseline with the same
/// binary: `python tools/sprt.py ENGINE ENGINE --old-opt Singular=false`.
#[derive(Clone, Copy, Default)]
pub struct Options {
    /// Track whether the static eval is rising compared with two plies ago and use that in
    /// reverse futility pruning, late move pruning and late move reductions.
    pub improving: bool,
    /// Counter-move heuristic plus continuation history in quiet move ordering.
    pub cont_hist: bool,
    /// Singular extensions: extend a hash move that is clearly better than all alternatives.
    pub singular: bool,
}

/// A tunable search constant, exposed as a UCI spin option (`name`, case-insensitive).
pub struct Tunable {
    pub name: &'static str,
    pub default: i32,
    pub min: i32,
    pub max: i32,
}

/// Every tunable search constant. The margins are in centipawns, so they depend on the scale of
/// the evaluation and should be retuned when the network changes (see `tools/spsa.py`).
/// Keep this list in the same order as the fields of `Params` and `Params::slot`.
pub const TUNABLES: &[Tunable] = &[
    Tunable { name: "RfpMargin", default: 80, min: 20, max: 250 },
    Tunable { name: "RfpDepth", default: 6, min: 2, max: 12 },
    Tunable { name: "FutBase", default: 100, min: 0, max: 300 },
    Tunable { name: "FutMargin", default: 90, min: 20, max: 250 },
    Tunable { name: "FutDepth", default: 5, min: 1, max: 10 },
    Tunable { name: "LmpBase", default: 3, min: 1, max: 12 },
    Tunable { name: "AspDelta", default: 25, min: 5, max: 100 },
    Tunable { name: "SeMargin", default: 2, min: 1, max: 8 },
    Tunable { name: "LmrBase", default: 75, min: 0, max: 200 },
    Tunable { name: "LmrDiv", default: 225, min: 100, max: 500 },
    Tunable { name: "SeeQuiet", default: 65, min: 10, max: 200 },
    Tunable { name: "SeeNoisy", default: 86, min: 10, max: 250 },
    Tunable { name: "HistPrune", default: 2187, min: 256, max: 8192 },
    Tunable { name: "HistLmr", default: 7947, min: 2048, max: 32768 },
    Tunable { name: "NmpDiv", default: 206, min: 50, max: 500 },
    Tunable { name: "QsFutility", default: 142, min: 0, max: 500 },
];

/// Current values of the tunable search constants (see `TUNABLES`).
#[derive(Clone, Copy)]
pub struct Params {
    /// Reverse futility pruning: margin per ply of depth, and the deepest depth it applies at.
    pub rfp_margin: i32,
    pub rfp_depth: i32,
    /// Futility pruning of quiet moves: eval + base + margin * depth <= alpha, up to fut_depth.
    pub fut_base: i32,
    pub fut_margin: i32,
    pub fut_depth: i32,
    /// Late move pruning: try at most lmp_base + depth^2 quiet moves (half when not improving).
    pub lmp_base: i32,
    /// Initial half-width of the aspiration window.
    pub asp_delta: i32,
    /// Singular extensions: the hash move must beat the others by se_margin * depth.
    pub se_margin: i32,
    /// Late move reductions: base / 100 + ln(depth) * ln(move number) / (div / 100).
    pub lmr_base: i32,
    pub lmr_div: i32,
    /// SEE pruning: skip quiet moves losing more than see_quiet * depth and captures losing
    /// more than see_noisy * depth.
    pub see_quiet: i32,
    pub see_noisy: i32,
    /// History pruning: skip quiet moves whose history is below -hist_prune * depth.
    pub hist_prune: i32,
    /// Late move reductions shrink by one ply per hist_lmr of history.
    pub hist_lmr: i32,
    /// Null-move reduction grows by one ply per nmp_div centipawns the eval is above beta.
    pub nmp_div: i32,
    /// Quiescence futility: skip captures that cannot lift the eval to alpha with this margin.
    pub qs_futility: i32,
}

impl Default for Params {
    /// The default value of every tunable.
    fn default() -> Params {
        let mut p = Params {
            rfp_margin: 0,
            rfp_depth: 0,
            fut_base: 0,
            fut_margin: 0,
            fut_depth: 0,
            lmp_base: 0,
            asp_delta: 0,
            se_margin: 0,
            lmr_base: 0,
            lmr_div: 0,
            see_quiet: 0,
            see_noisy: 0,
            hist_prune: 0,
            hist_lmr: 0,
            nmp_div: 0,
            qs_futility: 0,
        };
        for t in TUNABLES {
            *p.slot(&t.name.to_lowercase()).expect("every tunable has a field") = t.default;
        }
        p
    }
}

impl Params {
    /// The field for a lowercase option name.
    pub fn slot(&mut self, name: &str) -> Option<&mut i32> {
        Some(match name {
            "rfpmargin" => &mut self.rfp_margin,
            "rfpdepth" => &mut self.rfp_depth,
            "futbase" => &mut self.fut_base,
            "futmargin" => &mut self.fut_margin,
            "futdepth" => &mut self.fut_depth,
            "lmpbase" => &mut self.lmp_base,
            "aspdelta" => &mut self.asp_delta,
            "semargin" => &mut self.se_margin,
            "lmrbase" => &mut self.lmr_base,
            "lmrdiv" => &mut self.lmr_div,
            "seequiet" => &mut self.see_quiet,
            "seenoisy" => &mut self.see_noisy,
            "histprune" => &mut self.hist_prune,
            "histlmr" => &mut self.hist_lmr,
            "nmpdiv" => &mut self.nmp_div,
            "qsfutility" => &mut self.qs_futility,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub depth: i32,
    /// Time budget for the move: no new iteration is started once a fraction of it (scaled by
    /// how settled the best move is) has elapsed. `u64::MAX` = no limit.
    pub soft_ms: u64,
    /// Abort the search at this point. `u64::MAX` = no limit.
    pub hard_ms: u64,
    /// Don't start another iteration once this many nodes have been searched. `u64::MAX` = no limit.
    pub soft_nodes: u64,
    /// Abort the search after about this many nodes. `u64::MAX` = no limit.
    pub hard_nodes: u64,
}

impl Limits {
    pub fn fixed_depth(depth: i32) -> Limits {
        Limits { depth, soft_ms: u64::MAX, hard_ms: u64::MAX, soft_nodes: u64::MAX, hard_nodes: u64::MAX }
    }

    /// A node-limited search (used by datagen): iterations stop once `soft` nodes have been
    /// searched, and an iteration still running at `hard` nodes is aborted (its result discarded).
    pub fn nodes(soft: u64, hard: u64) -> Limits {
        Limits { depth: MAX_PLY as i32, soft_ms: u64::MAX, hard_ms: u64::MAX, soft_nodes: soft, hard_nodes: hard }
    }
}

pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
}

pub struct Searcher {
    stop: Arc<AtomicBool>,
    tt: TranspositionTable,
    /// `lmr[depth][move_number]`: how many plies to shave off late quiet moves.
    lmr: [[i32; 64]; 64],
    nodes: u64,
    start: Instant,
    hard_ms: u64,
    hard_nodes: u64,
    aborted: bool,
    iter_depth: i32,
    killers: [[Move; 2]; MAX_PLY],
    /// Quiet history `[side][from][to]`.
    history: [[[i16; 64]; 64]; 2],
    /// Capture history `[piece * 64 + to][captured piece type]`, flattened.
    cap_hist: Vec<i16>,
    pv: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    pub opts: Options,
    pub params: Params,
    /// Corrected static evaluation at each ply of the current line (-INF when in check).
    evals: [i32; MAX_PLY],
    /// `piece * 64 + to` of the move that led to each ply, or NO_PREV.
    prev: [usize; MAX_PLY],
    /// Move excluded from the search at a ply (set only for a singular-extension search).
    excluded: [Move; MAX_PLY],
    /// Counter-move table indexed by the previous move's `piece * 64 + to`.
    counters: Vec<Move>,
    /// Continuation history `[earlier piece/to][piece/to]`, flattened, shared by the 1-ply and
    /// 2-ply lookups.
    cont: Vec<i16>,
    /// Correction histories `[side to move][key]`: pawn structure, and each side's non-pawn
    /// pieces. Values are fixed point (CORR_GRAIN = 1 cp).
    corr_pawn: Vec<i32>,
    corr_np: [Vec<i32>; 2],
    /// Nodes spent below each root move (`from * 64 + to`) in the current search.
    root_nodes: Vec<u64>,
}

fn score_str(score: i32) -> String {
    if score.abs() >= MATE_BOUND {
        let plies = MATE - score.abs();
        let moves = (plies + 1) / 2;
        format!("mate {}", if score > 0 { moves } else { -moves })
    } else {
        format!("cp {score}")
    }
}

/// Mate scores are stored relative to the node, not the root, so they stay valid
/// when the same position is reached at a different ply.
#[inline]
fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s + ply as i32
    } else if s <= -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}

#[inline]
fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s - ply as i32
    } else if s <= -MATE_BOUND {
        s + ply as i32
    } else {
        s
    }
}

fn build_lmr(base: i32, div: i32) -> [[i32; 64]; 64] {
    let (base, div) = (base as f64 / 100.0, div.max(1) as f64 / 100.0);
    let mut t = [[0i32; 64]; 64];
    for d in 1..64 {
        for i in 1..64 {
            t[d][i] = (base + (d as f64).ln() * (i as f64).ln() / div) as i32;
        }
    }
    t
}

/// History bonus for a move that caused (or malus for one that failed to cause) a cutoff.
#[inline]
fn stat_bonus(depth: i32) -> i32 {
    (150 * depth - 100).clamp(0, 1600)
}

/// "Gravity" update: moves the entry towards +-HIST_MAX, more slowly the closer it is.
#[inline]
fn gravity(e: &mut i16, bonus: i32) {
    let v = *e as i32;
    *e = (v + bonus - v * bonus.abs() / HIST_MAX) as i16;
}

/// Index into a correction table from a set of bitboards (multiplicative hashing, top bits).
#[inline]
fn corr_index(key: u64) -> usize {
    (key >> (64 - CORR_BITS)) as usize
}

#[inline]
fn pawn_key(b: &Board) -> usize {
    corr_index(
        b.bb[WHITE][PAWN].wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ b.bb[BLACK][PAWN].wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(23),
    )
}

#[inline]
fn non_pawn_key(b: &Board, c: usize) -> usize {
    let p = &b.bb[c];
    corr_index(
        p[KNIGHT].wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ p[BISHOP].wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(13)
            ^ p[ROOK].wrapping_mul(0x1656_67B1_9E37_79F9).rotate_left(29)
            ^ p[QUEEN].wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(41)
            ^ p[KING].wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(53),
    )
}

/// Captured piece type of a capture.
#[inline]
fn victim(b: &Board, m: Move) -> usize {
    if m.flags() == FLAG_EP {
        PAWN
    } else {
        (b.mailbox[m.to()] % 6) as usize
    }
}

impl Searcher {
    pub fn set_hash_mb(&mut self, mb: usize) {
        self.tt.resize(mb);
    }

    /// Switch a search feature on or off by its lowercase UCI option name.
    /// Returns whether the name was recognised.
    pub fn set_flag(&mut self, name: &str, on: bool) -> bool {
        match name {
            "improving" => self.opts.improving = on,
            "conthist" => self.opts.cont_hist = on,
            "singular" => self.opts.singular = on,
            _ => return false,
        }
        true
    }

    /// Set a tunable search constant by its lowercase UCI option name (clamped to its range).
    /// Returns whether the name was recognised.
    pub fn set_param(&mut self, name: &str, value: i32) -> bool {
        let Some(t) = TUNABLES.iter().find(|t| t.name.to_lowercase() == name) else {
            return false;
        };
        let value = value.clamp(t.min, t.max);
        *self.params.slot(name).expect("every tunable has a field") = value;
        if name == "lmrbase" || name == "lmrdiv" {
            self.lmr = build_lmr(self.params.lmr_base, self.params.lmr_div);
        }
        true
    }

    /// Forget everything learned about the previous game.
    pub fn new_game(&mut self) {
        self.tt.clear();
        self.history = [[[0; 64]; 64]; 2];
        self.cap_hist.fill(0);
        self.cont.fill(0);
        self.counters.fill(Move::NONE);
        self.corr_pawn.fill(0);
        self.corr_np[0].fill(0);
        self.corr_np[1].fill(0);
    }

    pub fn new(stop: Arc<AtomicBool>) -> Box<Searcher> {
        let params = Params::default();
        Box::new(Searcher {
            stop,
            tt: TranspositionTable::new(16),
            lmr: build_lmr(params.lmr_base, params.lmr_div),
            nodes: 0,
            start: Instant::now(),
            hard_ms: u64::MAX,
            hard_nodes: u64::MAX,
            aborted: false,
            iter_depth: 0,
            killers: [[Move::NONE; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            cap_hist: vec![0; PT_SQ * 6],
            pv: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            opts: Options { improving: true, cont_hist: true, singular: true },
            params,
            evals: [-INF; MAX_PLY],
            prev: [NO_PREV; MAX_PLY],
            excluded: [Move::NONE; MAX_PLY],
            counters: vec![Move::NONE; PT_SQ],
            cont: vec![0; PT_SQ * PT_SQ],
            corr_pawn: vec![0; 2 * CORR_SIZE],
            corr_np: [vec![0; 2 * CORR_SIZE], vec![0; 2 * CORR_SIZE]],
            root_nodes: vec![0; 64 * 64],
        })
    }

    pub fn search(&mut self, b: &mut Board, limits: &Limits, report: bool) -> SearchResult {
        self.nodes = 0;
        self.start = Instant::now();
        self.hard_ms = limits.hard_ms;
        self.hard_nodes = limits.hard_nodes;
        self.aborted = false;
        self.tt.new_search();
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.prev = [NO_PREV; MAX_PLY];
        self.excluded = [Move::NONE; MAX_PLY];
        self.evals = [-INF; MAX_PLY];
        self.root_nodes.fill(0);
        if self.opts.cont_hist {
            self.cont.iter_mut().for_each(|h| *h /= 2);
        }
        self.cap_hist.iter_mut().for_each(|h| *h /= 2);
        for h in self.history.iter_mut().flatten().flatten() {
            *h /= 2;
        }

        let root_moves = legal_moves(b);
        let mut result = SearchResult {
            best: root_moves.first().copied().unwrap_or(Move::NONE),
            score: 0,
            depth: 0,
            nodes: 0,
        };
        // A forced move in a timed game needs no thinking.
        if root_moves.len() <= 1 && limits.soft_ms != u64::MAX {
            return result;
        }

        // How many iterations in a row the best move has stayed the same.
        let mut stability = 0usize;
        let max_depth = limits.depth.min(MAX_PLY as i32 - 2);
        for depth in 1..=max_depth {
            self.iter_depth = depth;
            let score = if depth >= 5 {
                // Aspiration window: search a narrow window around the last score and widen
                // it only if the result falls outside.
                let mut delta = self.params.asp_delta;
                let mut alpha = (result.score - delta).max(-INF);
                let mut beta = (result.score + delta).min(INF);
                loop {
                    let s = self.negamax(b, depth, alpha, beta, 0, true);
                    if self.aborted {
                        break s;
                    }
                    if s <= alpha {
                        beta = (alpha + beta) / 2;
                        alpha = (s - delta).max(-INF);
                    } else if s >= beta {
                        beta = (s + delta).min(INF);
                    } else {
                        break s;
                    }
                    delta += delta / 2;
                    if delta > 400 {
                        alpha = -INF;
                        beta = INF;
                    }
                }
            } else {
                self.negamax(b, depth, -INF, INF, 0, true)
            };
            if self.aborted {
                break;
            }
            if self.pv_len[0] > 0 {
                let best = self.pv[0][0];
                stability = if best == result.best { stability + 1 } else { 0 };
                result.best = best;
            }
            result.score = score;
            result.depth = depth;
            result.nodes = self.nodes;

            let elapsed = self.start.elapsed().as_millis() as u64;
            if report {
                let pv: Vec<String> =
                    self.pv[0][..self.pv_len[0]].iter().map(|m| m.to_uci()).collect();
                println!(
                    "info depth {} score {} nodes {} nps {} time {} pv {}",
                    depth,
                    score_str(score),
                    self.nodes,
                    self.nodes * 1000 / elapsed.max(1),
                    elapsed,
                    pv.join(" ")
                );
            }
            if limits.soft_ms != u64::MAX {
                // Spend less time when the best move is stable and took most of the effort,
                // more when it keeps changing or the alternatives were hard to refute.
                let mut scale = 0.5;
                if depth >= 6 {
                    let best_nodes = self.root_nodes[result.best.0 as usize & 4095] as f64;
                    let frac = best_nodes / self.nodes.max(1) as f64;
                    const STAB: [f64; 5] = [2.2, 1.4, 1.1, 0.9, 0.8];
                    scale *= (1.5 - frac) * 1.35 * STAB[stability.min(4)];
                }
                if elapsed as f64 >= limits.soft_ms as f64 * scale {
                    break;
                }
            }
            if self.nodes >= limits.soft_nodes {
                break;
            }
            // A found mate in N plies is proven once we have searched N plies.
            if score >= MATE_BOUND && depth >= MATE - score {
                break;
            }
        }
        result.nodes = self.nodes;
        result
    }

    #[inline]
    fn check_abort(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        // Depth 1 always completes so we always have a move to play.
        if self.iter_depth > 1 && (self.nodes & 2047) == 0 {
            if self.stop.load(Ordering::Relaxed)
                || self.nodes >= self.hard_nodes
                || self.start.elapsed().as_millis() as u64 >= self.hard_ms
            {
                self.aborted = true;
                return true;
            }
        }
        false
    }

    /// Static evaluation adjusted by the correction histories.
    #[inline]
    fn corrected_eval(&self, b: &Board, raw: i32) -> i32 {
        let s = b.side * CORR_SIZE;
        let c = self.corr_pawn[s + pawn_key(b)]
            + (self.corr_np[WHITE][s + non_pawn_key(b, WHITE)]
                + self.corr_np[BLACK][s + non_pawn_key(b, BLACK)])
                / 2;
        (raw + c / CORR_GRAIN).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Teach the correction histories that the search found `best` where the raw static
    /// eval said `raw`.
    fn update_correction(&mut self, b: &Board, raw: i32, best: i32, depth: i32) {
        let s = b.side * CORR_SIZE;
        let diff = ((best - raw) * CORR_GRAIN).clamp(-CORR_MAX, CORR_MAX);
        let w = (depth + 1).min(16);
        let upd = |e: &mut i32| {
            *e = ((*e * (256 - w) + diff * w) / 256).clamp(-CORR_MAX, CORR_MAX);
        };
        upd(&mut self.corr_pawn[s + pawn_key(b)]);
        upd(&mut self.corr_np[WHITE][s + non_pawn_key(b, WHITE)]);
        upd(&mut self.corr_np[BLACK][s + non_pawn_key(b, BLACK)]);
    }

    /// Combined quiet history (main + continuation) of a move by `piece` (a mailbox code).
    #[inline]
    fn quiet_history(&self, us: usize, m: Move, piece: usize, ply: usize) -> i32 {
        let mut h = self.history[us][m.from()][m.to()] as i32;
        if self.opts.cont_hist {
            let cur = piece * 64 + m.to();
            let p1 = self.prev[ply];
            if p1 < PT_SQ {
                h += self.cont[p1 * PT_SQ + cur] as i32;
            }
            if ply >= 1 {
                let p2 = self.prev[ply - 1];
                if p2 < PT_SQ {
                    h += self.cont[p2 * PT_SQ + cur] as i32;
                }
            }
        }
        h
    }

    #[inline]
    fn update_quiet(&mut self, us: usize, m: Move, piece: usize, ply: usize, bonus: i32) {
        gravity(&mut self.history[us][m.from()][m.to()], bonus);
        if self.opts.cont_hist {
            let cur = piece * 64 + m.to();
            let p1 = self.prev[ply];
            if p1 < PT_SQ {
                gravity(&mut self.cont[p1 * PT_SQ + cur], bonus);
            }
            if ply >= 1 {
                let p2 = self.prev[ply - 1];
                if p2 < PT_SQ {
                    gravity(&mut self.cont[p2 * PT_SQ + cur], bonus);
                }
            }
        }
    }

    #[inline]
    fn cap_index(b: &Board, m: Move) -> usize {
        ((b.mailbox[m.from()] as usize) * 64 + m.to()) * 6 + victim(b, m)
    }

    fn score_moves(&self, b: &Board, list: &mut MoveList, ply: usize, tt_move: Move) {
        let us = b.side;
        for i in 0..list.len {
            let m = list.moves[i];
            if m == tt_move {
                list.scores[i] = 1_000_000;
                continue;
            }
            let mut s = 0;
            if m.is_capture() {
                // Victim value first, then the capture history; captures that lose material
                // on the exchange sink below the quiet moves.
                let base = VALUE[victim(b, m)] * 16 + self.cap_hist[Self::cap_index(b, m)] as i32 / 8;
                s = if b.see_ge(m, 0) { 100_000 + base } else { -200_000 + base };
            }
            if m.is_promo() {
                s += 90_000 + m.promo_piece() as i32 * 1000;
            }
            if m.is_quiet() {
                s = if m == self.killers[ply][0] {
                    80_000
                } else if m == self.killers[ply][1] {
                    79_000
                } else if self.opts.cont_hist
                    && self.prev[ply] < PT_SQ
                    && self.counters[self.prev[ply]] == m
                {
                    78_000
                } else {
                    self.quiet_history(us, m, b.mailbox[m.from()] as usize, ply)
                };
            }
            list.scores[i] = s;
        }
    }

    #[inline]
    fn pick_best(list: &mut MoveList, start: usize) {
        let mut best = start;
        let mut best_s = list.scores[start];
        for j in start + 1..list.len {
            if list.scores[j] > best_s {
                best = j;
                best_s = list.scores[j];
            }
        }
        if best != start {
            list.moves.swap(start, best);
            list.scores.swap(start, best);
        }
    }

    fn negamax(
        &mut self,
        b: &mut Board,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        allow_null: bool,
    ) -> i32 {
        self.pv_len[ply] = 0;
        // A move excluded by a singular-extension search that is re-entering this ply.
        let excl = self.excluded[ply];
        self.excluded[ply] = Move::NONE;
        if self.check_abort() {
            return 0;
        }
        let is_pv = beta - alpha > 1;
        if ply > 0 {
            if b.halfmove >= 100 || b.is_repetition() {
                return 0;
            }
            // Mate distance pruning: no line from here can beat a mate already found nearer
            // the root.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(b);
        }

        let in_check = b.in_check();
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(b, alpha, beta, ply);
        }
        self.nodes += 1;

        // Transposition table: reuse earlier results for this position. We only cut off
        // in non-PV nodes (null window) so the principal variation stays intact.
        let mut tt_move = Move::NONE;
        let mut tt_score: i32 = 0;
        let mut tt_depth: i32 = -1;
        let mut tt_flag: u8 = FLAG_UPPER;
        let mut tt_hit = false;
        if let Some(e) = self.tt.probe(b.hash) {
            tt_hit = true;
            tt_move = Move(e.mv);
            tt_score = score_from_tt(e.score as i32, ply);
            tt_depth = e.depth as i32;
            tt_flag = e.flag;
            if ply > 0 && !is_pv && excl == Move::NONE && tt_depth >= depth {
                match tt_flag {
                    FLAG_EXACT => return tt_score,
                    FLAG_LOWER if tt_score >= beta => return tt_score,
                    FLAG_UPPER if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }

        // Internal iterative reduction: with no hash move to try first, search shallower;
        // the result will provide a move to order first next time.
        if depth >= 4 && tt_move == Move::NONE && !in_check {
            depth -= 1;
        }

        let raw_eval = if in_check { -INF } else { evaluate(b) };
        let static_eval = if in_check { -INF } else { self.corrected_eval(b, raw_eval) };
        self.evals[ply] = static_eval;
        // A hash score with a suitable bound is a better estimate than the static eval.
        let eval = if !in_check
            && tt_hit
            && tt_score.abs() < MATE_BOUND
            && (tt_flag == FLAG_EXACT
                || (tt_flag == FLAG_LOWER && tt_score > static_eval)
                || (tt_flag == FLAG_UPPER && tt_score < static_eval))
        {
            tt_score
        } else {
            static_eval
        };
        // Is the position getting better for us compared with two plies ago (or four, if we
        // were in check two plies ago)?
        let improving = self.opts.improving && !in_check && {
            let earlier = if ply >= 2 && self.evals[ply - 2] > -INF {
                self.evals[ply - 2]
            } else if ply >= 4 {
                self.evals[ply - 4]
            } else {
                -INF
            };
            earlier > -INF && static_eval > earlier
        };

        // Reverse futility pruning: if the eval is far above beta at shallow depth, the
        // position is almost certainly good enough to cut off without searching.
        let rfp_margin = self.params.rfp_margin * (depth - improving as i32);
        if !is_pv
            && !in_check
            && excl == Move::NONE
            && depth <= self.params.rfp_depth
            && beta.abs() < MATE_BOUND
            && eval - rfp_margin >= beta
        {
            return eval - rfp_margin;
        }

        // Null-move pruning: if we pass and still beat beta, this node is very likely a cutoff.
        if allow_null
            && !is_pv
            && excl == Move::NONE
            && !in_check
            && depth >= 3
            && ply > 0
            && beta.abs() < MATE_BOUND
            && b.has_non_pawn_material(b.side)
            && eval >= beta
            && static_eval >= beta - 20 * depth + 160
        {
            let r = 3 + depth / 3 + ((eval - beta) / self.params.nmp_div.max(1)).min(3);
            self.prev[ply + 1] = NO_PREV;
            b.make_null();
            let score = -self.negamax(b, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
            b.undo_null();
            if self.aborted {
                return 0;
            }
            if score >= beta {
                return if score >= MATE_BOUND { beta } else { score };
            }
        }

        let mut list = MoveList::new();
        generate(b, &mut list, false);
        self.score_moves(b, &mut list, ply, tt_move);

        let us = b.side;
        let orig_alpha = alpha;
        let mut legal = 0;
        let mut best = -INF;
        let mut best_move = Move::NONE;
        // Moves searched without causing a cutoff, for history maluses: (move, moved piece).
        let mut quiets: [(Move, usize); MAX_TRIED] = [(Move::NONE, 0); MAX_TRIED];
        let mut n_quiets = 0;
        let mut captures: [Move; MAX_TRIED] = [Move::NONE; MAX_TRIED];
        let mut n_captures = 0;

        for i in 0..list.len {
            Self::pick_best(&mut list, i);
            let m = list.moves[i];
            if m == excl {
                continue;
            }
            let moved = b.mailbox[m.from()] as usize;
            let quiet = m.is_quiet();
            let hist = if quiet { self.quiet_history(us, m, moved, ply) } else { 0 };

            // Shallow-depth pruning once we already have a move that avoids being mated.
            if ply > 0 && !in_check && legal > 0 && best > -MATE_BOUND {
                if quiet {
                    if !is_pv {
                        // Late move pruning: very late quiet moves at low depth rarely matter.
                        let lmp_limit = if self.opts.improving && !improving {
                            (self.params.lmp_base + depth * depth) / 2
                        } else {
                            self.params.lmp_base + depth * depth
                        };
                        if depth <= 4 && legal >= lmp_limit as usize {
                            continue;
                        }
                        // Futility: the eval is too far below alpha for a quiet move to recover.
                        if depth <= self.params.fut_depth
                            && eval + self.params.fut_base + self.params.fut_margin * depth <= alpha
                        {
                            continue;
                        }
                        // History pruning: quiet moves that keep failing here.
                        if depth <= 4 && hist < -self.params.hist_prune * depth {
                            continue;
                        }
                    }
                    // SEE pruning: quiet moves that hang material.
                    if depth <= 8 && !b.see_ge(m, -self.params.see_quiet * depth) {
                        continue;
                    }
                } else if depth <= 6 && !b.see_ge(m, -self.params.see_noisy * depth) {
                    // Captures that lose too much material on the exchange.
                    continue;
                }
            }

            // Singular extension: if the hash move is far better than every alternative
            // (all other moves fail low against a lowered bound in a reduced search), it is
            // probably the only good move, so search it one ply deeper.
            let mut ext: i32 = 0;
            if self.opts.singular
                && excl == Move::NONE
                && ply > 0
                && depth >= 8
                && m == tt_move
                && tt_depth >= depth - 3
                && tt_flag != FLAG_UPPER
                && tt_score.abs() < MATE_BOUND
            {
                let sbeta = tt_score - self.params.se_margin * depth;
                self.excluded[ply] = m;
                let s = self.negamax(b, (depth - 1) / 2, sbeta - 1, sbeta, ply, false);
                // The verification search shared this ply's principal-variation slot.
                self.pv_len[ply] = 0;
                if self.aborted {
                    return 0;
                }
                if s < sbeta {
                    ext = 1;
                } else if sbeta >= beta {
                    // Even without the hash move the position beats beta: cut off.
                    return sbeta;
                }
            }

            let cap_idx = if m.is_capture() { Self::cap_index(b, m) } else { 0 };
            if !b.make_move_legal(m) {
                continue;
            }
            legal += 1;
            self.prev[ply + 1] = moved * 64 + m.to();
            let nodes_before = self.nodes;

            // Principal variation search: the first move gets the full window; later
            // moves get a null window and are only re-searched if they beat alpha.
            let score = if legal == 1 {
                -self.negamax(b, depth - 1 + ext, -beta, -alpha, ply + 1, true)
            } else {
                // Late move reductions: quiet moves tried late in the ordering are probably
                // bad, so search them shallower first and only look deeper if they surprise us.
                let mut reduction = 0;
                if depth >= 3 && legal >= 4 && quiet && !in_check && !b.in_check() {
                    reduction = self.lmr[(depth as usize).min(63)][legal.min(63)];
                    if is_pv {
                        reduction -= 1;
                    }
                    if m == self.killers[ply][0] || m == self.killers[ply][1] {
                        reduction -= 1;
                    }
                    if self.opts.improving && !improving {
                        reduction += 1;
                    }
                    if tt_move.is_capture() {
                        reduction += 1;
                    }
                    reduction -= hist / self.params.hist_lmr.max(1);
                    reduction = reduction.clamp(0, depth - 2);
                }
                let mut s = -self.negamax(b, depth - 1 + ext - reduction, -alpha - 1, -alpha, ply + 1, true);
                if s > alpha && reduction > 0 && !self.aborted {
                    s = -self.negamax(b, depth - 1 + ext, -alpha - 1, -alpha, ply + 1, true);
                }
                if s > alpha && s < beta && !self.aborted {
                    s = -self.negamax(b, depth - 1 + ext, -beta, -alpha, ply + 1, true);
                }
                s
            };
            b.undo_move();
            if self.aborted {
                return 0;
            }
            if ply == 0 {
                self.root_nodes[m.0 as usize & 4095] += self.nodes - nodes_before;
            }

            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    // Update the principal variation.
                    self.pv[ply][0] = m;
                    let n = self.pv_len[ply + 1];
                    for j in 0..n {
                        self.pv[ply][j + 1] = self.pv[ply + 1][j];
                    }
                    self.pv_len[ply] = n + 1;

                    if alpha >= beta {
                        let bonus = stat_bonus(depth);
                        if quiet {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            if self.opts.cont_hist && self.prev[ply] < PT_SQ {
                                self.counters[self.prev[ply]] = m;
                            }
                            self.update_quiet(us, m, moved, ply, bonus);
                            // The quiet moves tried before it failed here: make them less
                            // attractive next time.
                            for &(q, pc) in &quiets[..n_quiets] {
                                self.update_quiet(us, q, pc, ply, -bonus);
                            }
                        } else if m.is_capture() {
                            gravity(&mut self.cap_hist[cap_idx], bonus);
                        }
                        for &c in &captures[..n_captures] {
                            // Recompute the index on the restored board.
                            let idx = Self::cap_index(b, c);
                            gravity(&mut self.cap_hist[idx], -bonus);
                        }
                        break;
                    }
                }
            }
            if quiet {
                if n_quiets < MAX_TRIED {
                    quiets[n_quiets] = (m, moved);
                    n_quiets += 1;
                }
            } else if m.is_capture() && n_captures < MAX_TRIED {
                captures[n_captures] = m;
                n_captures += 1;
            }
        }

        if legal == 0 {
            if excl != Move::NONE {
                // The excluded move was the only legal one.
                return alpha;
            }
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        let flag = if best >= beta {
            FLAG_LOWER
        } else if best > orig_alpha {
            FLAG_EXACT
        } else {
            FLAG_UPPER
        };
        if excl == Move::NONE {
            // A fail-low node has no meaningful best move.
            let store_move = if flag == FLAG_UPPER { Move::NONE } else { best_move };
            self.tt.store(b.hash, store_move, score_to_tt(best, ply), depth, flag);

            // Correction history: learn from quiet positions where the search result is
            // consistent with the bound (a fail high above the eval, a fail low below it).
            if !in_check
                && !(best_move != Move::NONE && !best_move.is_quiet() && flag != FLAG_UPPER)
                && best.abs() < MATE_BOUND
                && !(flag == FLAG_LOWER && best <= static_eval)
                && !(flag == FLAG_UPPER && best >= static_eval)
            {
                self.update_correction(b, raw_eval, best, depth);
            }
        }
        best
    }

    fn qsearch(&mut self, b: &mut Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.check_abort() {
            return 0;
        }
        self.nodes += 1;
        if ply >= MAX_PLY - 1 {
            return evaluate(b);
        }

        let mut tt_move = Move::NONE;
        let mut tt_entry = None;
        if let Some(e) = self.tt.probe(b.hash) {
            let s = score_from_tt(e.score as i32, ply);
            match e.flag {
                FLAG_EXACT => return s,
                FLAG_LOWER if s >= beta => return s,
                FLAG_UPPER if s <= alpha => return s,
                _ => {}
            }
            tt_move = Move(e.mv);
            tt_entry = Some((s, e.flag));
        }

        let in_check = b.in_check();
        let orig_alpha = alpha;
        let mut best;
        let mut stand_pat = -INF;
        if in_check {
            // No standing pat in check: every evasion is searched.
            best = -INF;
        } else {
            stand_pat = self.corrected_eval(b, evaluate(b));
            if let Some((s, f)) = tt_entry {
                if s.abs() < MATE_BOUND
                    && ((f == FLAG_LOWER && s > stand_pat) || (f == FLAG_UPPER && s < stand_pat))
                {
                    stand_pat = s;
                }
            }
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            best = stand_pat;
        }

        let mut list = MoveList::new();
        generate(b, &mut list, !in_check);
        self.score_moves(b, &mut list, ply, tt_move);

        let mut best_move = Move::NONE;
        let mut legal = 0;
        for i in 0..list.len {
            Self::pick_best(&mut list, i);
            let m = list.moves[i];
            if !in_check {
                if m.is_capture() && !m.is_promo() {
                    // Delta pruning: even winning the victim cannot lift us to alpha.
                    if stand_pat + VALUE[victim(b, m)] + self.params.qs_futility <= alpha
                        && !b.see_ge(m, 1)
                    {
                        continue;
                    }
                    if !b.see_ge(m, 0) {
                        continue;
                    }
                }
            } else if legal > 0 && best > -MATE_BOUND && m.is_quiet() && !b.see_ge(m, 0) {
                // In check with an escape already found: skip evasions that hang material.
                continue;
            }
            if !b.make_move_legal(m) {
                continue;
            }
            legal += 1;
            let score = -self.qsearch(b, -beta, -alpha, ply + 1);
            b.undo_move();
            if self.aborted {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        if in_check && legal == 0 {
            return -MATE + ply as i32;
        }

        let flag = if best >= beta {
            FLAG_LOWER
        } else if best > orig_alpha {
            FLAG_EXACT
        } else {
            FLAG_UPPER
        };
        self.tt.store(b.hash, best_move, score_to_tt(best, ply), 0, flag);
        best
    }
}
