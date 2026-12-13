//! AggroChess NNUE: (768 -> 256) x 2 -> SCReLU -> 1 with 8 output buckets by piece count.
//!
//! The network is trained only on AggroChess's own self-play games (see `datagen.rs`), so it
//! is AggroChess's judgement, learned. It gives the *objective* part of the evaluation; the
//! personality (extra king danger against the opponent, trade aversion and so on) is still
//! added on top in `eval.rs`, and the sacrifice bonus and contempt still live in the search.
//!
//! Accumulators are updated incrementally as the search makes moves (`Accumulator::apply`),
//! and refreshed from scratch whenever the search enters a position it has no accumulator for.
//!
//! King buckets (file format `AGN2`): each perspective's 768 piece-square inputs are repeated
//! for a few positions of that perspective's own king (HalfKA-style, Stockfish), and its
//! board is mirrored left-right when its king stands on files e-h. With 4 buckets, from the
//! perspective's own side after mirroring: rank 1 files a-b, rank 1 files c-d, rank 2, ranks
//! 3-8. A king move that changes its own perspective's bucket or mirroring refreshes that
//! perspective only, from a per-thread cache of accumulators (a "Finny table") updated by the
//! difference in pieces. Old `AGNN` files load as one bucket without mirroring, exactly as
//! before; the opposite-coloured-bishop net is such a file.

use cozy_chess::{Board, Color, Move, Piece, Square};
use std::sync::OnceLock;

pub const H: usize = 256;
/// piece-square inputs per king bucket
const INPUTS: usize = 768;
/// king buckets of the 4-bucket layout, by the perspective's own (flipped, mirrored) king square
const KB4: [u8; 64] = {
    let mut t = [3u8; 64];
    let mut f = 0;
    while f < 8 {
        t[f] = if f <= 1 || f >= 6 { 0 } else { 1 };
        t[8 + f] = 2;
        f += 1;
    }
    t
};
const BUCKETS: usize = 8;
const SCALE: i32 = 400;
const QA: i32 = 255;
const QB: i32 = 64;

static NET_BYTES: &[u8] = include_bytes!("../aggro.nnue");

/// Output scale in percent. The net's evaluations come out larger than the classical
/// evaluation's (it learned from game results too), so they are scaled down to the classical
/// scale that the search margins and the personality layer were tuned for.
pub static OUT_SCALE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(67);

pub struct Net {
    ft_w: Vec<i16>,
    ft_b: Vec<i16>,
    out_w: Vec<i16>,
    out_b: Vec<i32>,
    /// king buckets (1 = none) and left-right mirroring by the king's file
    nb: usize,
    mirror: bool,
}

impl Net {
    /// Where a perspective's features start and how its squares are transformed, for its own
    /// king on `ksq`: (bucket offset, square xor).
    #[inline(always)]
    fn xform(&self, persp: usize, ksq: usize) -> (usize, usize) {
        let flip = if persp == 0 { 0 } else { 56 };
        let k = ksq ^ flip;
        let m = if self.mirror && (k & 7) >= 4 { 7 } else { 0 };
        let kb = if self.nb == 1 { 0 } else { KB4[k ^ m] as usize };
        (kb * INPUTS, flip ^ m)
    }

    #[inline(always)]
    fn row(&self, (base, xor): (usize, usize), persp: usize, color: usize, piece: usize, sq: usize) -> &[i16] {
        let f = base + (if color == persp { 0 } else { 384 }) + piece * 64 + (sq ^ xor);
        &self.ft_w[f * H..f * H + H]
    }
}

static NET: OnceLock<Net> = OnceLock::new();

/// A second net for opposite-coloured bishop endings (one bishop a side, nothing else but
/// pawns) in which a bishop is buried behind its own pawns and cannot move. Then the game is
/// a pawn ending in all but name, one spare pawn tempo can decide it (Salai's 1.f4!!), and
/// the main net, which counts the bishop, is far off. It is the main net trained further on
/// such endings; keeping that in a net of its own leaves the main net's judgement of every
/// other position exactly as it was.
static OCB_BYTES: &[u8] = include_bytes!("../aggro-ocb.nnue");
static OCB: OnceLock<Net> = OnceLock::new();
pub static OCB_NET_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

#[inline]
fn ocb_net() -> &'static Net {
    OCB.get_or_init(|| match std::env::var("AGGRO_OCBNET") {
        Ok(f) => parse(&std::fs::read(f).expect("AGGRO_OCBNET file")),
        Err(_) => parse(OCB_BYTES),
    })
}

/// Is this an ending the second net is for?
#[inline]
pub fn is_ocb(board: &Board) -> bool {
    OCB_NET_ON.load(std::sync::atomic::Ordering::Relaxed) && crate::eval::ocb_scale(board).is_some() && crate::eval::buried_bishop(board)
}

/// The second net's verdict (side to move's view). Worked out from scratch: these endings
/// have few pieces, and the search keeps no accumulators for them.
pub fn evaluate_ocb(board: &Board) -> i32 {
    let n = ocb_net();
    let mut a = Accumulator::default();
    a.refresh_with(n, board);
    a.evaluate_with(n, board)
}

fn parse(v: &[u8]) -> Net {
    let rd32 = |o: usize| u32::from_le_bytes(v[o..o + 4].try_into().unwrap()) as usize;
    let (nb, mirror, mut off) = match &v[0..4] {
        b"AGNN" => (1, false, 8),
        // AGN2: hidden size, king buckets, mirror flag
        b"AGN2" => (rd32(8), rd32(12) != 0, 16),
        _ => panic!("bad network file"),
    };
    assert!(nb == 1 || nb == 4, "unsupported number of king buckets: {}", nb);
    let h = rd32(4);
    assert_eq!(h, H, "network has a different hidden size");
    let mut rd = |n: usize| -> Vec<i16> {
        let r = (0..n).map(|i| i16::from_le_bytes([v[off + 2 * i], v[off + 2 * i + 1]])).collect();
        off += 2 * n;
        r
    };
    let ft_w = rd(nb * INPUTS * H);
    let ft_b = rd(H);
    let out_w = rd(BUCKETS * 2 * H);
    let out_b = (0..BUCKETS).map(|i| i32::from_le_bytes(v[off + 4 * i..off + 4 * i + 4].try_into().unwrap())).collect();
    Net { ft_w, ft_b, out_w, out_b, nb, mirror }
}

/// Does the main net have king buckets or mirroring (so king moves may need a refresh)?
pub fn kings_matter() -> bool {
    let n = net();
    n.nb > 1 || n.mirror
}

/// Finny table: per thread, for every (perspective, king bucket, mirroring), the accumulator
/// and the pieces it was last computed for. A refresh then only adds and removes what differs.
struct FinnyEntry {
    acc: [i16; H],
    bb: [u64; 12],
}

thread_local! {
    /// (the net the table belongs to, its entries)
    static FINNY: std::cell::RefCell<(usize, Vec<FinnyEntry>)> = const { std::cell::RefCell::new((0, Vec::new())) };
}

/// One perspective of the accumulator for `board`, computed from scratch.
fn refresh_persp_plain(n: &Net, out: &mut [i16; H], persp: usize, board: &Board) {
    out.copy_from_slice(&n.ft_b);
    let ksq = board.king(if persp == 0 { Color::White } else { Color::Black }) as usize;
    let x = n.xform(persp, ksq);
    for color in [Color::White, Color::Black] {
        for piece in Piece::ALL {
            for sq in board.colored_pieces(color, piece) {
                add(out, n.row(x, persp, color as usize, piece as usize, sq as usize));
            }
        }
    }
}

/// One perspective of the main net's accumulator for `board`, through the Finny table.
fn refresh_persp_finny(n: &Net, out: &mut [i16; H], persp: usize, board: &Board) {
    let ksq = board.king(if persp == 0 { Color::White } else { Color::Black }) as usize;
    let x = n.xform(persp, ksq);
    let mirrored = (x.1 & 7) != 0;
    let idx = (persp * n.nb + x.0 / INPUTS) * 2 + mirrored as usize;
    FINNY.with(|f| {
        let mut f = f.borrow_mut();
        let id = n as *const Net as usize;
        if f.0 != id {
            f.0 = id;
            f.1.clear();
        }
        let f = &mut f.1;
        if f.len() != 2 * n.nb * 2 {
            f.clear();
            for _ in 0..2 * n.nb * 2 {
                let mut acc = [0i16; H];
                acc.copy_from_slice(&n.ft_b);
                f.push(FinnyEntry { acc, bb: [0; 12] });
            }
        }
        let e = &mut f[idx];
        for color in [Color::White, Color::Black] {
            for piece in Piece::ALL {
                let i = color as usize * 6 + piece as usize;
                let cur = board.colored_pieces(color, piece).0;
                let (on, off) = (cur & !e.bb[i], e.bb[i] & !cur);
                for s in cozy_chess::BitBoard(on) {
                    add(&mut e.acc, n.row(x, persp, color as usize, piece as usize, s as usize));
                }
                for s in cozy_chess::BitBoard(off) {
                    sub(&mut e.acc, n.row(x, persp, color as usize, piece as usize, s as usize));
                }
                e.bb[i] = cur;
            }
        }
        out.copy_from_slice(&e.acc);
    });
}

fn refresh_persp(n: &Net, out: &mut [i16; H], persp: usize, board: &Board) {
    if n.nb > 1 || n.mirror {
        refresh_persp_finny(n, out, persp, board)
    } else {
        refresh_persp_plain(n, out, persp, board)
    }
}

/// The v4.7.0 king-bucket net: 4 king buckets with horizontal mirroring (AGN2 format),
/// warm-started from the main net and trained on 3.4M self-play positions (personality off).
/// Used only outside long thinks: at long thinks it lost the Weird Check (F10/P6) and X2 in
/// the 30 s studies, so long thinks keep the main net. On by default (it passed the gates in
/// v4.7.0); AGGRO_KB4=0 turns it off, AGGRO_KB4NET=<file> replaces it.
static KB4_BYTES: &[u8] = include_bytes!("../aggro-kb4.nnue");
static KB4_NET: OnceLock<Net> = OnceLock::new();
/// The AGGRO_KB4 switch.
pub static KB4_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// Set by the search at its start: the king-bucket net for this search (KB4_ON and not a
/// long think). Constant during a search, so every accumulator of a search uses one net.
pub static FAST_NET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn kb4_net() -> &'static Net {
    KB4_NET.get_or_init(|| match std::env::var("AGGRO_KB4NET") {
        Ok(f) => parse(&std::fs::read(f).expect("AGGRO_KB4NET file")),
        Err(_) => parse(KB4_BYTES),
    })
}

#[inline]
pub fn net() -> &'static Net {
    if FAST_NET.load(std::sync::atomic::Ordering::Relaxed) {
        return kb4_net();
    }
    NET.get_or_init(|| match std::env::var("AGGRO_NET") {
        Ok(f) => parse(&std::fs::read(f).expect("AGGRO_NET file")),
        Err(_) => parse(NET_BYTES),
    })
}

#[derive(Clone)]
#[repr(C, align(64))]
pub struct Accumulator {
    /// [white perspective, black perspective]
    pub v: [[i16; H]; 2],
}

impl Default for Accumulator {
    fn default() -> Self {
        Accumulator { v: [[0; H]; 2] }
    }
}

#[inline(always)]
fn add(acc: &mut [i16; H], w: &[i16]) {
    for (a, b) in acc.iter_mut().zip(w) {
        *a = a.wrapping_add(*b);
    }
}

#[inline(always)]
fn sub(acc: &mut [i16; H], w: &[i16]) {
    for (a, b) in acc.iter_mut().zip(w) {
        *a = a.wrapping_sub(*b);
    }
}

impl Accumulator {
    pub fn refresh(&mut self, board: &Board) {
        self.refresh_with(net(), board)
    }

    fn refresh_with(&mut self, n: &Net, board: &Board) {
        if n.nb == 1 && !n.mirror {
            // (the original loop order, piece by piece for both perspectives)
            for persp in 0..2 {
                self.v[persp].copy_from_slice(&n.ft_b);
            }
            let xs = [n.xform(0, 0), n.xform(1, 0)];
            for color in [Color::White, Color::Black] {
                for piece in Piece::ALL {
                    for sq in board.colored_pieces(color, piece) {
                        for persp in 0..2 {
                            add(&mut self.v[persp], n.row(xs[persp], persp, color as usize, piece as usize, sq as usize));
                        }
                    }
                }
            }
            return;
        }
        for persp in 0..2 {
            refresh_persp(n, &mut self.v[persp], persp, board);
        }
    }

    /// Update `self` (a copy of the parent's accumulator) for `mv` played on `board` (the
    /// position *before* the move).
    pub fn apply(&mut self, board: &Board, mv: Move) {
        let src = self.clone();
        self.apply_from(&src, board, mv);
    }

    /// `self` = `parent` updated for `mv` played on `board` (the position before the move),
    /// in one pass over the weights (no separate copy, one add/sub sweep per perspective).
    pub fn apply_from(&mut self, parent: &Accumulator, board: &Board, mv: Move) {
        self.apply_from_child(parent, board, mv, None)
    }

    /// `apply_from`, with the position after the move if the caller has it (a king move that
    /// changes its own perspective's king bucket refreshes that perspective from it).
    pub fn apply_from_child(&mut self, parent: &Accumulator, board: &Board, mv: Move, child: Option<&Board>) {
        self.apply_with(net(), parent, board, mv, child)
    }

    fn apply_with(&mut self, n: &Net, parent: &Accumulator, board: &Board, mv: Move, child: Option<&Board>) {
        let us = board.side_to_move();
        let piece = match board.piece_on(mv.from) {
            Some(p) => p,
            None => {
                self.v = parent.v;
                return;
            }
        };
        // (color, piece, square) features to add and to remove
        let mut adds: [(Color, Piece, Square); 2] = [(us, piece, mv.to); 2];
        let mut subs: [(Color, Piece, Square); 2] = [(us, piece, mv.from); 2];
        let (na, ns);
        if piece == Piece::King && board.colors(us).has(mv.to) {
            // castling: cozy-chess encodes it as the king capturing its own rook
            let rank = mv.from.rank();
            let short = mv.to.file() > mv.from.file();
            let (kf, rf) = if short {
                (cozy_chess::File::G, cozy_chess::File::F)
            } else {
                (cozy_chess::File::C, cozy_chess::File::D)
            };
            subs = [(us, Piece::King, mv.from), (us, Piece::Rook, mv.to)];
            adds = [(us, Piece::King, Square::new(kf, rank)), (us, Piece::Rook, Square::new(rf, rank))];
            na = 2;
            ns = 2;
        } else {
            adds[0] = (us, mv.promotion.unwrap_or(piece), mv.to);
            na = 1;
            if let Some(cap) = board.piece_on(mv.to) {
                subs[1] = (!us, cap, mv.to);
                ns = 2;
            } else if piece == Piece::Pawn && mv.from.file() != mv.to.file() {
                subs[1] = (!us, Piece::Pawn, Square::new(mv.to.file(), mv.from.rank()));
                ns = 2;
            } else {
                ns = 1;
            }
        }
        for persp in 0..2 {
            let pc = if persp == 0 { Color::White } else { Color::Black };
            let kings = n.nb > 1 || n.mirror;
            let x = n.xform(persp, if kings { board.king(pc) as usize } else { 0 });
            if piece == Piece::King && pc == us && kings {
                // this perspective's own king moved: a new bucket or mirroring means its
                // features all change, so it is refreshed (from the Finny table)
                let to = if na == 2 { adds[0].2 } else { mv.to };
                if n.xform(persp, to as usize) != x {
                    let owned;
                    let c = match child {
                        Some(c) => c,
                        None => {
                            let mut c = board.clone();
                            c.play_unchecked(mv);
                            owned = c;
                            &owned
                        }
                    };
                    refresh_persp(n, &mut self.v[persp], persp, c);
                    continue;
                }
            }
            let w = |(c, p, sq): (Color, Piece, Square)| n.row(x, persp, c as usize, p as usize, sq as usize);
            let a0 = w(adds[0]);
            let s0 = w(subs[0]);
            let a1 = if na > 1 { Some(w(adds[1])) } else { None };
            let s1 = if ns > 1 { Some(w(subs[1])) } else { None };
            update(&mut self.v[persp], &parent.v[persp], a0, s0, a1, s1);
        }
    }

    /// Evaluation from the side to move's point of view, centipawns.
    pub fn evaluate(&self, board: &Board) -> i32 {
        self.evaluate_with(net(), board)
    }

    fn evaluate_with(&self, n: &Net, board: &Board) -> i32 {
        let stm = board.side_to_move() as usize;
        let count = board.occupied().len() as usize;
        let bucket = ((count.max(2) - 2) / 4).min(BUCKETS - 1);
        let ow = &n.out_w[bucket * 2 * H..(bucket + 1) * 2 * H];
        let sum = screlu_dot(&self.v[stm], &ow[..H]) + screlu_dot(&self.v[1 - stm], &ow[H..]);
        let y = sum / QA as i64 + n.out_b[bucket] as i64;
        let scale = OUT_SCALE.load(std::sync::atomic::Ordering::Relaxed) as i64;
        (y * SCALE as i64 * scale / (100 * (QA * QB) as i64)) as i32
    }
}

static AVX2: OnceLock<bool> = OnceLock::new();

#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        *AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
fn update_body(out: &mut [i16; H], src: &[i16; H], a0: &[i16], s0: &[i16], a1: Option<&[i16]>, s1: Option<&[i16]>) {
    let (a0, s0) = (&a0[..H], &s0[..H]);
    match (a1, s1) {
        (None, None) => {
            for i in 0..H {
                out[i] = src[i].wrapping_add(a0[i]).wrapping_sub(s0[i]);
            }
        }
        (None, Some(s1)) => {
            let s1 = &s1[..H];
            for i in 0..H {
                out[i] = src[i].wrapping_add(a0[i]).wrapping_sub(s0[i]).wrapping_sub(s1[i]);
            }
        }
        (Some(a1), Some(s1)) => {
            let (a1, s1) = (&a1[..H], &s1[..H]);
            for i in 0..H {
                out[i] = src[i].wrapping_add(a0[i]).wrapping_add(a1[i]).wrapping_sub(s0[i]).wrapping_sub(s1[i]);
            }
        }
        (Some(a1), None) => {
            let a1 = &a1[..H];
            for i in 0..H {
                out[i] = src[i].wrapping_add(a0[i]).wrapping_add(a1[i]).wrapping_sub(s0[i]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_avx2(out: &mut [i16; H], src: &[i16; H], a0: &[i16], s0: &[i16], a1: Option<&[i16]>, s1: Option<&[i16]>) {
    update_body(out, src, a0, s0, a1, s1)
}

#[inline(always)]
fn update(out: &mut [i16; H], src: &[i16; H], a0: &[i16], s0: &[i16], a1: Option<&[i16]>, s1: Option<&[i16]>) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: AVX2 support was checked at run time
            return unsafe { update_avx2(out, src, a0, s0, a1, s1) };
        }
    }
    update_body(out, src, a0, s0, a1, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2(acc: &[i16; H], w: &[i16]) -> i64 {
    screlu_dot_body(acc, w)
}

#[inline(always)]
fn screlu_dot(acc: &[i16; H], w: &[i16]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: AVX2 support was checked at run time
            return unsafe { screlu_dot_avx2(acc, w) };
        }
    }
    screlu_dot_body(acc, w)
}

#[inline(always)]
fn screlu_dot_body(acc: &[i16; H], w: &[i16]) -> i64 {
    // (v * w) fits in i16 because |w| <= 127 and v <= 255; multiply by v again in i32
    let mut total: i64 = 0;
    for (ca, cw) in acc.chunks_exact(32).zip(w.chunks_exact(32)) {
        let mut s: i32 = 0;
        for (a, b) in ca.iter().zip(cw) {
            let v = (*a).clamp(0, QA as i16);
            let vw = v.wrapping_mul(*b);
            s += vw as i32 * v as i32;
        }
        total += s as i64;
    }
    total
}

/// One-off evaluation (refreshes an accumulator from scratch).
pub fn evaluate_fresh(board: &Board) -> i32 {
    if is_ocb(board) {
        return evaluate_ocb(board);
    }
    let mut a = Accumulator::default();
    a.refresh(board);
    a.evaluate(board)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random net with king buckets and mirroring (small weights, so nothing overflows).
    fn random_kb_net() -> &'static Net {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut r = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 61) as i16 - 30
        };
        let n = Net {
            ft_w: (0..4 * INPUTS * H).map(|_| r()).collect(),
            ft_b: (0..H).map(|_| r()).collect(),
            out_w: (0..BUCKETS * 2 * H).map(|_| r()).collect(),
            out_b: vec![0; BUCKETS],
            nb: 4,
            mirror: true,
        };
        Box::leak(Box::new(n))
    }

    #[test]
    fn king_bucket_layout() {
        let n = random_kb_net();
        // White: e1 is mirrored to d1 (bucket 1), g1 to b1 (bucket 0), c1 stays (bucket 1)
        assert_eq!(n.xform(0, Square::E1 as usize), (INPUTS, 7));
        assert_eq!(n.xform(0, Square::G1 as usize), (0, 7));
        assert_eq!(n.xform(0, Square::C1 as usize), (INPUTS, 0));
        assert_eq!(n.xform(0, Square::B2 as usize), (2 * INPUTS, 0));
        assert_eq!(n.xform(0, Square::E4 as usize), (3 * INPUTS, 7));
        // Black sees its own back rank as rank 1: g8 is bucket 0, mirrored
        assert_eq!(n.xform(1, Square::G8 as usize), (0, 56 ^ 7));
        assert_eq!(n.xform(1, Square::D7 as usize), (2 * INPUTS, 56));
    }

    /// With king buckets and mirroring, incremental updates (with refreshes from the Finny
    /// table on king moves) must equal a refresh from scratch, through castling, captures,
    /// promotions and en passant.
    #[test]
    fn king_buckets_incremental_matches_refresh() {
        let n = random_kb_net();
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut king_refreshes = 0;
        for game in 0..150 {
            let mut b = Board::default();
            let mut acc = Accumulator::default();
            acc.refresh_with(n, &b);
            for _ in 0..160 {
                let mut moves = Vec::new();
                b.generate_moves(|m| {
                    moves.extend(m);
                    false
                });
                if moves.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let m = moves[(seed % moves.len() as u64) as usize];
                let mut next = Accumulator::default();
                let mut child = b.clone();
                child.play_unchecked(m);
                if b.piece_on(m.from) == Some(Piece::King) {
                    king_refreshes += 1;
                }
                // half the time without the child (the update makes it itself)
                next.apply_with(n, &acc, &b, m, if game % 2 == 0 { Some(&child) } else { None });
                b = child;
                let mut plain = Accumulator::default();
                for persp in 0..2 {
                    refresh_persp_plain(n, &mut plain.v[persp], persp, &b);
                }
                assert!(next.v == plain.v, "mismatch after {} in {}", m, b);
                let mut fin = Accumulator::default();
                fin.refresh_with(n, &b);
                assert!(fin.v == plain.v, "Finny refresh differs in {}", b);
                acc = next;
            }
        }
        assert!(king_refreshes > 100);
    }
}
