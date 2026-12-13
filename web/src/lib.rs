//! Endgame for the browser: a small C-style interface over the engine library, compiled to
//! `wasm32-unknown-unknown` with no bindings generator.
//!
//! Strings go in through a buffer: JavaScript calls `eg_input(len)` for a pointer, writes `len`
//! UTF-8 bytes there, then calls the function with `len`. Strings come back as a pointer to
//! the output buffer with its length in `eg_out_len()`; it stays valid until the next call.
//!
//! The host (see `www/worker.js`) provides `env.host_now_ms` and `env.host_emit`, used by the
//! search for its clock and its `info` lines (see `endgame::platform`).

use endgame::board::Board;
use endgame::movegen::legal_moves;
use endgame::nnue;
use endgame::search::{Limits, Searcher};
use endgame::types::*;
use std::cell::RefCell;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

struct Engine {
    board: Board,
    searcher: Box<Searcher>,
}

thread_local! {
    static ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn with_engine<R>(f: impl FnOnce(&mut Engine) -> R) -> R {
    ENGINE.with(|e| {
        let mut e = e.borrow_mut();
        let engine = e.get_or_insert_with(|| {
            let _ = nnue::load_default();
            let mut searcher = Searcher::new(Arc::new(AtomicBool::new(false)));
            searcher.set_hash_mb(32);
            Engine { board: Board::startpos(), searcher }
        });
        f(engine)
    })
}

fn input(len: usize) -> String {
    INPUT.with(|i| String::from_utf8_lossy(&i.borrow()[..len]).into_owned())
}

fn output(s: &str) -> *const u8 {
    OUTPUT.with(|o| {
        let mut o = o.borrow_mut();
        o.clear();
        o.push_str(s);
        o.as_ptr()
    })
}

fn find_move(b: &mut Board, text: &str) -> Option<Move> {
    legal_moves(b).into_iter().find(|m| m.to_uci() == text)
}

/// `startpos [moves ...]` or `fen <fen> [moves ...]`, as in the UCI `position` command.
fn parse_position(text: &str) -> Option<Board> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut i = 1;
    let mut board = match tokens.first() {
        Some(&"startpos") => Board::startpos(),
        Some(&"fen") => {
            let mut parts = Vec::new();
            while i < tokens.len() && tokens[i] != "moves" {
                parts.push(tokens[i]);
                i += 1;
            }
            Board::from_fen(&parts.join(" ")).ok()?
        }
        _ => return None,
    };
    if tokens.get(i) == Some(&"moves") {
        for text in &tokens[i + 1..] {
            let m = find_move(&mut board, text)?;
            board.make_move(m);
        }
    }
    Some(board)
}

/// Standard algebraic notation for a legal move `m` in position `b`.
fn san(b: &mut Board, m: Move) -> String {
    let flags = m.flags();
    let mut s = if flags == FLAG_KCASTLE {
        "O-O".to_string()
    } else if flags == FLAG_QCASTLE {
        "O-O-O".to_string()
    } else {
        let piece = (b.mailbox[m.from()] % 6) as usize;
        let from = sq_name(m.from());
        let mut s = String::new();
        if piece == PAWN {
            if m.is_capture() {
                s.push_str(&from[..1]);
            }
        } else {
            s.push(['P', 'N', 'B', 'R', 'Q', 'K'][piece]);
            // Disambiguate between pieces of the same kind that can reach the same square.
            let rivals: Vec<Move> = legal_moves(b)
                .into_iter()
                .filter(|o| {
                    o.to() == m.to()
                        && o.from() != m.from()
                        && (b.mailbox[o.from()] % 6) as usize == piece
                })
                .collect();
            if !rivals.is_empty() {
                let same_file = rivals.iter().any(|o| o.from() % 8 == m.from() % 8);
                let same_rank = rivals.iter().any(|o| o.from() / 8 == m.from() / 8);
                if !same_file {
                    s.push_str(&from[..1]);
                } else if !same_rank {
                    s.push_str(&from[1..]);
                } else {
                    s.push_str(&from);
                }
            }
        }
        if m.is_capture() {
            s.push('x');
        }
        s.push_str(&sq_name(m.to()));
        if m.is_promo() {
            s.push('=');
            s.push(['P', 'N', 'B', 'R', 'Q', 'K'][m.promo_piece()]);
        }
        s
    };
    b.make_move(m);
    if b.in_check() {
        s.push(if legal_moves(b).is_empty() { '#' } else { '+' });
    }
    b.undo_move();
    s
}

/// A pointer to `len` writable bytes for the next string argument.
#[no_mangle]
pub extern "C" fn eg_input(len: usize) -> *mut u8 {
    INPUT.with(|i| {
        let mut i = i.borrow_mut();
        if i.len() < len {
            i.resize(len, 0);
        }
        i.as_mut_ptr()
    })
}

/// Length of the string the last call returned.
#[no_mangle]
pub extern "C" fn eg_out_len() -> usize {
    OUTPUT.with(|o| o.borrow().len())
}

/// Load the network and set up the start position (also done lazily by every other call).
#[no_mangle]
pub extern "C" fn eg_init() {
    with_engine(|_| ());
}

/// Forget everything learned in the previous game (hash table, histories).
#[no_mangle]
pub extern "C" fn eg_new_game() {
    with_engine(|e| {
        e.board = Board::startpos();
        e.searcher.new_game();
    });
}

/// Set the position from the input string; returns 1 on success, 0 if it did not parse.
#[no_mangle]
pub extern "C" fn eg_set_position(len: usize) -> i32 {
    let text = input(len);
    with_engine(|e| match parse_position(&text) {
        Some(b) => {
            e.board = b;
            1
        }
        None => 0,
    })
}

/// Search the current position for `movetime_ms` milliseconds (0 = no time limit) or to
/// `depth` plies (0 = no depth limit) and return the best move in UCI notation. Progress is
/// reported through `host_emit` as UCI `info` lines.
#[no_mangle]
pub extern "C" fn eg_go(movetime_ms: u32, depth: i32) -> *const u8 {
    let best = with_engine(|e| {
        let hard_ms = if movetime_ms == 0 { u64::MAX } else { movetime_ms as u64 };
        let depth = if depth <= 0 { 64 } else { depth };
        let limits = Limits {
            depth,
            soft_ms: u64::MAX,
            hard_ms,
            soft_nodes: u64::MAX,
            hard_nodes: u64::MAX,
        };
        e.searcher.search(&mut e.board, &limits, true).best.to_uci()
    });
    output(&best)
}

/// The legal moves in the current position, in UCI notation, separated by spaces.
#[no_mangle]
pub extern "C" fn eg_legal() -> *const u8 {
    let moves = with_engine(|e| {
        legal_moves(&mut e.board).iter().map(|m| m.to_uci()).collect::<Vec<_>>().join(" ")
    });
    output(&moves)
}

/// The input string's UCI moves, played in turn from the current position, in standard
/// algebraic notation (separated by spaces). Stops at the first move that is not legal.
/// The current position is left unchanged.
#[no_mangle]
pub extern "C" fn eg_san(len: usize) -> *const u8 {
    let text = input(len);
    let line = with_engine(|e| {
        let mut out = Vec::new();
        for t in text.split_whitespace() {
            let Some(m) = find_move(&mut e.board, t) else { break };
            out.push(san(&mut e.board, m));
            e.board.make_move(m);
        }
        for _ in 0..out.len() {
            e.board.undo_move();
        }
        out.join(" ")
    });
    output(&line)
}

/// `checkmate`, `stalemate`, `draw50`, `repetition`, `insufficient` or `ongoing`.
#[no_mangle]
pub extern "C" fn eg_status() -> *const u8 {
    let status = with_engine(|e| {
        let b = &mut e.board;
        if legal_moves(b).is_empty() {
            if b.in_check() { "checkmate" } else { "stalemate" }
        } else if b.halfmove >= 100 {
            "draw50"
        } else if b.repetitions() >= 2 {
            "repetition"
        } else if b.insufficient_material() {
            "insufficient"
        } else {
            "ongoing"
        }
    });
    output(status)
}

/// The current position as FEN.
#[no_mangle]
pub extern "C" fn eg_fen() -> *const u8 {
    let fen = with_engine(|e| e.board.to_fen());
    output(&fen)
}
