//! Win/draw/loss model (Stockfish's win_rate_model, as Lc0 uses WDL): the probability of each
//! result from a score and the material on the board.
//!
//! With v the score in centipawns from the side's view and m the non-pawn material on the
//! board in pawns (N 3, B 3, R 5, Q 9, both sides, clamped to 0..62), x = m / 62:
//!   P(win)  = 1 / (1 + exp((a(x) - v) / b(x)))
//!   P(loss) = 1 / (1 + exp((a(x) + v) / b(x)))
//!   P(draw) = 1 - P(win) - P(loss)
//! a and b are cubic polynomials in x, fitted by `tools/fit_wdl.py` on AggroChess's own
//! datagen records (personality off: objective scores and real game results).

use cozy_chess::{Board, Piece};

/// a(x) and b(x) coefficients (constant term first), from tools/fit_wdl.py
pub const AS: [f64; 4] = [398.241, -585.963, 46.543, 263.352];
pub const BS: [f64; 4] = [160.868, -159.652, -69.916, 212.666];

/// Non-pawn material on the board in pawns (both sides), clamped to 0..62.
pub fn material(board: &Board) -> i32 {
    let n = (board.pieces(Piece::Knight).len() + board.pieces(Piece::Bishop).len()) as i32 * 3
        + board.pieces(Piece::Rook).len() as i32 * 5
        + board.pieces(Piece::Queen).len() as i32 * 9;
    n.clamp(0, 62)
}

fn params(m: i32) -> (f64, f64) {
    let x = m.clamp(0, 62) as f64 / 62.0;
    let poly = |c: &[f64; 4]| c[0] + x * (c[1] + x * (c[2] + x * c[3]));
    (poly(&AS).max(1.0), poly(&BS).max(5.0))
}

/// (P(win), P(draw), P(loss)) for a score `v` (centipawns, the side's view) with `m` pawns of
/// non-pawn material on the board.
pub fn wdl(v: i32, m: i32) -> (f64, f64, f64) {
    let (a, b) = params(m);
    let v = v as f64;
    let w = 1.0 / (1.0 + ((a - v) / b).exp());
    let l = 1.0 / (1.0 + ((a + v) / b).exp());
    let d = (1.0 - w - l).max(0.0);
    (w, d, l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_sum_to_one() {
        for m in [0, 7, 20, 31, 45, 62] {
            for v in [-3000, -800, -150, -1, 0, 1, 99, 400, 2500] {
                let (w, d, l) = wdl(v, m);
                assert!((w + d + l - 1.0).abs() < 1e-9, "v {} m {}: {} {} {}", v, m, w, d, l);
                assert!(w >= 0.0 && d >= 0.0 && l >= 0.0);
            }
        }
    }

    #[test]
    fn monotonic_in_the_score() {
        for m in [0, 15, 30, 46, 62] {
            let mut prev = wdl(-2000, m);
            for v in (-1990..=2000).step_by(10) {
                let cur = wdl(v, m);
                assert!(cur.0 >= prev.0, "win falls at v {} m {}", v, m);
                assert!(cur.2 <= prev.2, "loss rises at v {} m {}", v, m);
                prev = cur;
            }
            // draws peak at an even score and fall off both ways
            let d0 = wdl(0, m).1;
            assert!(wdl(300, m).1 < d0 && wdl(-300, m).1 < d0);
            assert!((wdl(250, m).1 - wdl(-250, m).1).abs() < 1e-12);
        }
    }

    #[test]
    fn fewer_pieces_more_draws() {
        // at an even score an endgame is more drawish than a middlegame
        assert!(wdl(0, 6).1 > wdl(0, 40).1);
    }
}
