//! Solid parts above each other in one cell of the minimap, and the tunnels between them.

use std::cmp::Ordering;

use crate::minimap_render::GRID_RES;

const MIN_TUNNEL_CLEARANCE_HU: i32 = 72;
const MAX_SPANS_PER_CELL: usize = 6;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CellSpan {
    pub(crate) lo: i32,
    pub(crate) hi: i32,
    /// Whether its underside is a ceiling. Terrain that faces up has none: a mountain on top of
    /// ground is solid, and nobody walks below it.
    pub(crate) ceiling: bool,
    /// Whether terrain that players stand on runs through it.
    pub(crate) ground: bool,
}

impl CellSpan {
    /// Whether players fit between `floor` and this span. A rock that sticks in a mountain has its
    /// underside in the ground, so terrain over terrain never leaves room.
    fn is_roof_over(&self, floor: &Self) -> bool {
        self.ceiling
            && !(self.ground && floor.ground)
            && self.lo - floor.hi >= MIN_TUNNEL_CLEARANCE_HU
    }

    fn join(&mut self, other: Self) {
        self.ceiling = match self.lo.cmp(&other.lo) {
            Ordering::Less => self.ceiling,
            Ordering::Equal => self.ceiling || other.ceiling,
            Ordering::Greater => other.ceiling,
        };
        self.ground |= other.ground;
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
    }
}

pub(crate) struct SpanAccum {
    spans: Vec<[CellSpan; MAX_SPANS_PER_CELL]>,
    span_len: Vec<u8>,
}

impl SpanAccum {
    pub(crate) fn new() -> Self {
        let len = GRID_RES * GRID_RES;
        Self {
            spans: vec![[CellSpan::default(); MAX_SPANS_PER_CELL]; len],
            span_len: vec![0; len],
        }
    }

    pub(crate) fn push_span(&mut self, idx: usize, new: CellSpan) {
        let CellSpan { lo, hi, .. } = new;
        if hi < lo {
            return;
        }
        let len = self.span_len[idx] as usize;
        let row = &mut self.spans[idx];
        for span in row.iter_mut().take(len) {
            if lo <= span.hi + 2 && hi >= span.lo - 2 {
                span.join(new);
                return;
            }
        }
        if len < MAX_SPANS_PER_CELL {
            row[len] = new;
            self.span_len[idx] = (len + 1) as u8;
        } else {
            let mut best = 0usize;
            let mut best_gap = i32::MAX;
            for (k, span) in row.iter().enumerate() {
                let gap = (lo - span.hi).max(span.lo - hi).max(0);
                if gap < best_gap {
                    best_gap = gap;
                    best = k;
                }
            }
            row[best].join(new);
        }
    }

    pub(crate) fn finalize_tunnels(&mut self, tunnel_out: &mut [bool]) {
        for (idx, out) in tunnel_out.iter_mut().enumerate() {
            let mut len = self.span_len[idx] as usize;
            if len < 2 {
                continue;
            }
            let row = &mut self.spans[idx][..len];
            row.sort_unstable_by_key(|s| (s.lo, s.hi));
            let mut w = 0usize;
            for r in 1..len {
                if row[r].lo <= row[w].hi + 2 {
                    let next = row[r];
                    row[w].join(next);
                } else {
                    w += 1;
                    row[w] = row[r];
                }
            }
            len = w + 1;
            *out = row[..len].windows(2).any(|w| w[1].is_roof_over(&w[0]));
        }
        drop_overhangs(tunnel_out);
    }
}

/// Keeps only places at least two cells wide: a rock that leans over its foot is no tunnel.
fn drop_overhangs(tunnel: &mut [bool]) {
    let roofed = tunnel.to_vec();
    tunnel.fill(false);
    for y in 0..GRID_RES - 1 {
        for x in 0..GRID_RES - 1 {
            let i = y * GRID_RES + x;
            let square = [i, i + 1, i + GRID_RES, i + GRID_RES + 1];
            if square.iter().all(|&k| roofed[k]) {
                square.iter().for_each(|&k| tunnel[k] = true);
            }
        }
    }
}
