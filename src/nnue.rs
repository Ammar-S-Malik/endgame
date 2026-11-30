//! NNUE: an efficiently updatable neural-network evaluation.
//!
//! Architecture: (768 x KING_BUCKETS) inputs -> H hidden (per perspective, shared weights) ->
//! clipped ReLU or squared clipped ReLU (SCReLU) -> concat(side to move, other side) -> 1 output.
//! The output layer has OUT_BUCKETS separate sets of weights, chosen by the number of pieces on
//! the board.
//!
//! * Input feature = (piece colour relative to the perspective, piece type, square), where
//!   the black perspective mirrors the board vertically. 2 * 6 * 64 = 768 features per bucket.
//! * King buckets: the feature block used for a perspective depends on where that
//!   perspective's own king stands (see `king_layout`). In a *mirrored* network, a perspective
//!   whose king is on the e-h files also flips the board left to right, so both halves of the
//!   board share weights and the 8 buckets cover the a-d half in finer detail.
//! * The hidden layer ("accumulator") is a sum of the weight rows of the active features, so
//!   moving a piece only adds and subtracts a few rows instead of recomputing everything. When
//!   a king move changes its perspective's layout (bucket or flip), that accumulator is rebuilt
//!   through a `RefreshCache`, which only applies the pieces that differ from the last time that
//!   layout was used.
//! * Weights are quantised to i16: feature weights and biases scaled by QA, output weights
//!   scaled by QB, so inference is integer-only.
//!
//! File format v3 (little endian): magic "ENN3", u32 H, u32 KING_BUCKETS, u32 OUT_BUCKETS,
//! u32 flags (FLAG_SCRELU | FLAG_MIRROR), then i16 ft_w[KING_BUCKETS*768*H], i16 ft_b[H],
//! i16 out_w[OUT_BUCKETS*2*H], i32 out_b[OUT_BUCKETS]. Output bucket `k` uses
//! out_w[k*2*H ..][..2*H] and out_b[k]. Version 2 files (magic "ENN2", no flags field: clipped
//! ReLU, not mirrored) are still read.

use crate::board::Board;
use std::sync::atomic::{AtomicPtr, Ordering};

/// Hidden layer size. The trainer (`trainer/train.py --hidden`) must use the same value.
pub const H: usize = 256;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
/// Network output of 1.0 corresponds to this many centipawns.
pub const SCALE: i32 = 400;
/// Features in one king bucket (2 colours * 6 piece types * 64 squares).
pub const BUCKET_INPUTS: usize = 768;
pub const KING_BUCKETS: usize = 8;
pub const INPUTS: usize = BUCKET_INPUTS * KING_BUCKETS;
pub const OUT_BUCKETS: usize = 8;
pub const MAGIC: &[u8; 4] = b"ENN3";
pub const MAGIC_V2: &[u8; 4] = b"ENN2";
const HEADER: usize = 20;
const HEADER_V2: usize = 16;
/// Flag bit: the hidden layer uses squared clipped ReLU instead of clipped ReLU.
pub const FLAG_SCRELU: u32 = 1;
/// Flag bit: horizontally mirrored king buckets.
pub const FLAG_MIRROR: u32 = 2;
/// Largest |quantised output weight| a SCReLU network may have. With activations up to QA this
/// keeps `activation * weight` within i16 and one perspective's sum within i32.
pub const SCRELU_MAX_OUT_W: i16 = 127;
/// Distinct accumulator layouts per perspective (bucket x flip), see `layout_key`.
const LAYOUT_KEYS: usize = KING_BUCKETS * 2;

pub type Accumulators = [[i16; H]; 2];

pub struct Net {
    /// `ft_w[feature * H + i]`, `INPUTS * H` values.
    pub ft_w: Vec<i16>,
    pub ft_b: [i16; H],
    /// `out_w[bucket * 2 * H + i]`; the first `H` weights multiply the side to move's hidden
    /// layer, the next `H` the other side's.
    pub out_w: Vec<i16>,
    pub out_b: [i32; OUT_BUCKETS],
    /// Squared clipped ReLU (true) or clipped ReLU (false).
    pub screlu: bool,
    /// Horizontally mirrored king buckets.
    pub mirrored: bool,
}

/// The active network (null = none, use the handcrafted evaluation). Networks are installed
/// by leaking a `Box`, so a pointer read here stays valid forever; swapping a network leaks
/// the old one (a few MB), which only happens on a UCI option change.
static NET: AtomicPtr<Net> = AtomicPtr::new(std::ptr::null_mut());

/// The default network, embedded in the binary at build time.
pub static DEFAULT_NET: &[u8] = include_bytes!("../net/endgame-v3.nnue");

const fn body_size() -> usize {
    2 * (INPUTS * H + H + OUT_BUCKETS * 2 * H) + 4 * OUT_BUCKETS
}

/// Size in bytes of a network file in the current format (v3).
pub const fn file_size() -> usize {
    HEADER + body_size()
}

/// The active network, if any. When `None`, the engine uses its handcrafted evaluation.
#[inline]
pub fn net() -> Option<&'static Net> {
    // SAFETY: the pointer is either null or comes from `Box::leak`, so it is never freed.
    unsafe { NET.load(Ordering::Relaxed).as_ref() }
}

fn install(net: Net) {
    NET.store(Box::leak(Box::new(net)), Ordering::Relaxed);
}

/// Switch to the handcrafted evaluation.
pub fn disable() {
    NET.store(std::ptr::null_mut(), Ordering::Relaxed);
}

/// Install the network embedded in the binary.
pub fn load_default() -> Result<(), String> {
    load_bytes(DEFAULT_NET)
}

/// The king-dependent part of a perspective's feature layout: `(bucket, flip)`, where `flip`
/// is XORed into every square (7 mirrors the files, 0 leaves them). `ksq` is the perspective's
/// own king square on the real board.
///
/// The king's square is seen from the perspective's side (rank 0 = its own back rank), in rank
/// groups {0}, {1}, {2,3}, {4..7}. Not mirrored: times file halves {a-d}, {e-h}. Mirrored: a
/// king on e-h flips the board so it stands on a-d, then times file pairs {a,b}, {c,d}.
#[inline]
pub fn king_layout(mirrored: bool, perspective: usize, ksq: usize) -> (usize, usize) {
    let rel = if perspective == 0 { ksq } else { ksq ^ 56 };
    let rank = rel / 8;
    let file = rel % 8;
    let rank_group = match rank {
        0 => 0,
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    };
    if mirrored {
        let flip = if file >= 4 { 7 } else { 0 };
        (rank_group * 2 + ((file ^ flip) >= 2) as usize, flip)
    } else {
        (rank_group * 2 + (file >= 4) as usize, 0)
    }
}

/// King bucket for a perspective whose own king stands on `ksq` (a real board square).
#[inline]
pub fn king_bucket(mirrored: bool, perspective: usize, ksq: usize) -> usize {
    king_layout(mirrored, perspective, ksq).0
}

/// A number that changes exactly when a perspective's accumulator has to be rebuilt.
#[inline]
pub fn layout_key(mirrored: bool, perspective: usize, ksq: usize) -> usize {
    let (bucket, flip) = king_layout(mirrored, perspective, ksq);
    bucket * 2 + (flip != 0) as usize
}

/// Number of the output head used for a position with `piece_count` pieces (kings included).
#[inline]
pub fn output_bucket(piece_count: u32) -> usize {
    (((piece_count.max(2) - 2) / 4) as usize).min(OUT_BUCKETS - 1)
}

/// Feature index of a piece (`code` = colour * 6 + type) on `sq`, seen from `perspective`,
/// whose own king stands on `ksq`.
#[inline]
pub fn feature(mirrored: bool, perspective: usize, code: usize, sq: usize, ksq: usize) -> usize {
    let (bucket, flip) = king_layout(mirrored, perspective, ksq);
    let color = code / 6;
    let pt = code % 6;
    let base = if perspective == 0 {
        (color * 6 + pt) * 64 + (sq ^ flip)
    } else {
        ((color ^ 1) * 6 + pt) * 64 + (sq ^ 56 ^ flip)
    };
    bucket * BUCKET_INPUTS + base
}

#[inline]
fn add_row(a: &mut [i16; H], r: &[i16; H]) {
    for i in 0..H {
        a[i] = a[i].wrapping_add(r[i]);
    }
}

#[inline]
fn sub_row(a: &mut [i16; H], r: &[i16; H]) {
    for i in 0..H {
        a[i] = a[i].wrapping_sub(r[i]);
    }
}

/// `a += sum(adds) - sum(subs)`, in a single pass over the accumulator for the usual move
/// shapes (quiet move, capture, castling). The arithmetic wraps like a full refresh does, so the
/// result is the same whatever the order.
#[inline]
fn update_fused(a: &mut [i16; H], adds: &[&[i16; H]], subs: &[&[i16; H]]) {
    match (adds.len(), subs.len()) {
        (1, 1) => {
            let (x, y) = (adds[0], subs[0]);
            for i in 0..H {
                a[i] = a[i].wrapping_add(x[i]).wrapping_sub(y[i]);
            }
        }
        (1, 2) => {
            let (x, y, z) = (adds[0], subs[0], subs[1]);
            for i in 0..H {
                a[i] = a[i].wrapping_add(x[i]).wrapping_sub(y[i]).wrapping_sub(z[i]);
            }
        }
        (2, 2) => {
            let (x, w, y, z) = (adds[0], adds[1], subs[0], subs[1]);
            for i in 0..H {
                a[i] = a[i].wrapping_add(x[i]).wrapping_add(w[i]).wrapping_sub(y[i]).wrapping_sub(z[i]);
            }
        }
        _ => {
            for r in adds {
                add_row(a, r);
            }
            for r in subs {
                sub_row(a, r);
            }
        }
    }
}

/// Clipped ReLU dot product of one perspective's accumulator with its output weights.
#[inline]
fn crelu_dot(acc: &[i16; H], w: &[i16]) -> i32 {
    let w: &[i16; H] = w.try_into().expect("H output weights");
    let mut sum = 0i32;
    for i in 0..H {
        sum += (acc[i].clamp(0, QA as i16) as i32) * (w[i] as i32);
    }
    sum
}

/// SCReLU dot product: sum of clamp(x)^2 * w. `clamp(x) * w` fits i16 because |w| is at most
/// SCRELU_MAX_OUT_W (checked when the network is loaded), which lets the compiler use 16-bit
/// multiplies; the sum of one perspective (at most H * 255^2 * 127) fits i32.
#[inline]
fn screlu_dot(acc: &[i16; H], w: &[i16]) -> i32 {
    let w: &[i16; H] = w.try_into().expect("H output weights");
    let mut sum = 0i32;
    for i in 0..H {
        let v = acc[i].clamp(0, QA as i16);
        sum += (v.wrapping_mul(w[i]) as i32) * (v as i32);
    }
    sum
}

/// One remembered accumulator per (perspective, layout), with the pieces it was built from.
#[derive(Clone)]
struct CacheEntry {
    acc: [i16; H],
    /// Bitboard per piece code (`colour * 6 + type`).
    pieces: [u64; 12],
}

/// Accumulator refresh cache (a "Finny table"). When a king move changes its perspective's
/// layout, the new accumulator is built from the one last used with that layout, adding and
/// removing only the pieces that differ, instead of from scratch. Entries belong to one network
/// and are reset automatically when a different network is used.
#[derive(Clone, Default)]
pub struct RefreshCache {
    /// Address of the network the entries were built with (0 = none yet).
    net: usize,
    /// `entries[perspective * LAYOUT_KEYS + key]`.
    entries: Vec<CacheEntry>,
}

impl RefreshCache {
    pub fn new() -> RefreshCache {
        RefreshCache::default()
    }

    fn prepare(&mut self, net: &Net) {
        let id = net as *const Net as usize;
        if self.net != id {
            self.net = id;
            // An entry for an empty board: just the bias.
            self.entries = vec![CacheEntry { acc: net.ft_b, pieces: [0; 12] }; 2 * LAYOUT_KEYS];
        }
    }
}

impl Net {
    pub fn from_bytes(bytes: &[u8]) -> Result<Net, String> {
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let (header, flags) = match bytes.get(0..4) {
            Some(m) if m == MAGIC && bytes.len() >= HEADER => (HEADER, rd(16)),
            Some(m) if m == MAGIC_V2 && bytes.len() >= HEADER_V2 => (HEADER_V2, 0),
            _ => {
                return Err(
                    "not an Endgame NNUE v2/v3 file (convert an older network with tools/convert_net.py)".to_string(),
                )
            }
        };
        if flags & !(FLAG_SCRELU | FLAG_MIRROR) != 0 {
            return Err(format!("unknown network flags {flags:#x}"));
        }
        let (h, kb, ob) = (rd(4) as usize, rd(8) as usize, rd(12) as usize);
        if h != H || kb != KING_BUCKETS || ob != OUT_BUCKETS {
            return Err(format!(
                "network is {h}/{kb}/{ob} (hidden/king buckets/output buckets), engine is built for {H}/{KING_BUCKETS}/{OUT_BUCKETS}"
            ));
        }
        if bytes.len() != header + body_size() {
            return Err(format!("bad file size {} (expected {})", bytes.len(), header + body_size()));
        }
        let mut pos = header;
        let mut read_i16 = |n: usize| -> Vec<i16> {
            let v: Vec<i16> = bytes[pos..pos + 2 * n]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            pos += 2 * n;
            v
        };
        let ft_w = read_i16(INPUTS * H);
        let ft_b_v = read_i16(H);
        let out_w = read_i16(OUT_BUCKETS * 2 * H);
        let mut ft_b = [0i16; H];
        ft_b.copy_from_slice(&ft_b_v);
        let mut out_b = [0i32; OUT_BUCKETS];
        for k in 0..OUT_BUCKETS {
            out_b[k] = i32::from_le_bytes(bytes[pos + 4 * k..pos + 4 * k + 4].try_into().unwrap());
        }
        let net = Net {
            ft_w,
            ft_b,
            out_w,
            out_b,
            screlu: flags & FLAG_SCRELU != 0,
            mirrored: flags & FLAG_MIRROR != 0,
        };
        if net.screlu && net.out_w.iter().any(|w| w.unsigned_abs() > SCRELU_MAX_OUT_W as u16) {
            return Err(format!("SCReLU network has an output weight outside +-{SCRELU_MAX_OUT_W}"));
        }
        Ok(net)
    }

    /// The network in the current file format (v3).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(file_size());
        v.extend_from_slice(MAGIC);
        let flags = if self.screlu { FLAG_SCRELU } else { 0 } | if self.mirrored { FLAG_MIRROR } else { 0 };
        for x in [H as u32, KING_BUCKETS as u32, OUT_BUCKETS as u32, flags] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.ft_w.iter().chain(self.ft_b.iter()).chain(self.out_w.iter()) {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.out_b.iter() {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    /// The weight row of a feature.
    #[inline]
    fn row(&self, feature: usize) -> &[i16; H] {
        self.ft_w[feature * H..][..H].try_into().expect("H weights per feature")
    }

    /// Feature index in this network's layout (see the free function `feature`).
    #[inline]
    pub fn feature_of(&self, perspective: usize, code: usize, sq: usize, ksq: usize) -> usize {
        feature(self.mirrored, perspective, code, sq, ksq)
    }

    /// Rebuild one perspective's accumulator from scratch (`ksq` = that perspective's own king).
    /// This is the reference the incremental updates are tested against.
    pub fn refresh_perspective(&self, mailbox: &[u8; 64], ksq: usize, p: usize, out: &mut [i16; H]) {
        *out = self.ft_b;
        for sq in 0..64 {
            let code = mailbox[sq] as usize;
            if code < 12 {
                add_row(out, self.row(self.feature_of(p, code, sq, ksq)));
            }
        }
    }

    /// Rebuild both accumulators from scratch.
    pub fn refresh(&self, b: &Board) -> Accumulators {
        let mut acc = [self.ft_b; 2];
        for p in 0..2 {
            self.refresh_perspective(&b.mailbox, b.king_sq(p), p, &mut acc[p]);
        }
        acc
    }

    /// Rebuild perspective `p`'s accumulator through the refresh cache. `pieces` are the board's
    /// bitboards (`[colour][piece type]`) and `ksq` is that perspective's own king square.
    pub fn refresh_cached(
        &self,
        cache: &mut RefreshCache,
        pieces: &[[u64; 6]; 2],
        ksq: usize,
        p: usize,
        out: &mut [i16; H],
    ) {
        cache.prepare(self);
        let e = &mut cache.entries[p * LAYOUT_KEYS + layout_key(self.mirrored, p, ksq)];
        for code in 0..12 {
            let now = pieces[code / 6][code % 6];
            let mut removed = e.pieces[code] & !now;
            let mut added = now & !e.pieces[code];
            while removed != 0 {
                let sq = removed.trailing_zeros() as usize;
                removed &= removed - 1;
                sub_row(&mut e.acc, self.row(self.feature_of(p, code, sq, ksq)));
            }
            while added != 0 {
                let sq = added.trailing_zeros() as usize;
                added &= added - 1;
                add_row(&mut e.acc, self.row(self.feature_of(p, code, sq, ksq)));
            }
            e.pieces[code] = now;
        }
        *out = e.acc;
    }

    /// Bring the accumulators up to date after a move. `pieces` are the board's bitboards after
    /// the move, `changes` lists every piece the move added or removed as (piece code, square,
    /// added), and `old_ksq` / `new_ksq` hold both kings' squares before and after the move. A
    /// perspective whose king moved into another layout is rebuilt through the cache; the other
    /// is updated incrementally in one pass.
    pub fn apply(
        &self,
        acc: &mut Accumulators,
        cache: &mut RefreshCache,
        pieces: &[[u64; 6]; 2],
        changes: &[(usize, usize, bool)],
        old_ksq: [usize; 2],
        new_ksq: [usize; 2],
    ) {
        for p in 0..2 {
            let ksq = new_ksq[p];
            if layout_key(self.mirrored, p, ksq) != layout_key(self.mirrored, p, old_ksq[p]) {
                self.refresh_cached(cache, pieces, ksq, p, &mut acc[p]);
            } else {
                let mut adds: [&[i16; H]; 5] = [&self.ft_b; 5];
                let mut subs: [&[i16; H]; 5] = [&self.ft_b; 5];
                let (mut na, mut ns) = (0, 0);
                for &(code, sq, add) in changes {
                    let r = self.row(self.feature_of(p, code, sq, ksq));
                    if add {
                        adds[na] = r;
                        na += 1;
                    } else {
                        subs[ns] = r;
                        ns += 1;
                    }
                }
                update_fused(&mut acc[p], &adds[..na], &subs[..ns]);
            }
        }
    }

    /// Evaluate from the side to move's point of view, in centipawns. `piece_count` is the
    /// number of pieces on the board (kings included); it selects the output head.
    #[inline]
    pub fn evaluate(&self, acc: &Accumulators, side: usize, piece_count: u32) -> i32 {
        let us = &acc[side];
        let them = &acc[side ^ 1];
        let bucket = output_bucket(piece_count);
        let (w_us, w_them) = self.out_w[bucket * 2 * H..][..2 * H].split_at(H);
        // The output before dividing by QA * QB. SCReLU sums are scaled by QA^2 * QB, so they
        // are divided by QA first. All divisions truncate toward zero, as in the trainer's
        // reference evaluation.
        let out = if self.screlu {
            (screlu_dot(us, w_us) as i64 + screlu_dot(them, w_them) as i64) / QA as i64
                + self.out_b[bucket] as i64
        } else {
            crelu_dot(us, w_us) as i64 + crelu_dot(them, w_them) as i64 + self.out_b[bucket] as i64
        };
        (out * SCALE as i64 / (QA * QB) as i64) as i32
    }
}

/// Load a network from a file and make it the engine's evaluation. Boards created or
/// refreshed afterwards pick it up (see `Board::refresh_nnue`).
pub fn load_file(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    load_bytes(&bytes)
}

/// Install a network from raw bytes.
pub fn load_bytes(bytes: &[u8]) -> Result<(), String> {
    install(Net::from_bytes(bytes)?);
    Ok(())
}
