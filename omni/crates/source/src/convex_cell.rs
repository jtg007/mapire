//! Convex pieces of space that are cut by planes, to turn the tree of an old map into blocks.

use glam::DVec3;
use omni_map::Plane;

pub(crate) const ON_PLANE: f64 = 0.01;

#[derive(Clone)]
pub(crate) struct Side {
    /// Points away from the cell.
    pub plane: Plane,
    pub outline: Vec<DVec3>,
}

#[derive(Clone)]
pub(crate) struct Cell {
    pub sides: Vec<Side>,
}

/// The part of `outline` in front of the plane.
pub(crate) fn in_front(outline: &[DVec3], normal: DVec3, distance: f64) -> Vec<DVec3> {
    let height = |p: DVec3| normal.dot(p) - distance;
    let mut out = Vec::with_capacity(outline.len() + 1);
    for (i, &here) in outline.iter().enumerate() {
        let next = outline[(i + 1) % outline.len()];
        let (a, b) = (height(here), height(next));
        if a >= -ON_PLANE {
            out.push(here);
        }
        if (a > ON_PLANE && b < -ON_PLANE) || (a < -ON_PLANE && b > ON_PLANE) {
            out.push(here.lerp(next, a / (a - b)));
        }
    }
    out
}

/// Twice the area times the normal, by the direction the corners run.
fn turned_area(outline: &[DVec3]) -> DVec3 {
    let Some(&first) = outline.first() else {
        return DVec3::ZERO;
    };
    let fan = outline.windows(2).skip(1);
    fan.map(|w| (w[0] - first).cross(w[1] - first)).sum()
}

pub(crate) fn area(outline: &[DVec3]) -> f64 {
    turned_area(outline).length() * 0.5
}

/// The part of `outline` inside of `other`; both lie in the plane with this normal.
pub(crate) fn overlap(outline: &[DVec3], other: &[DVec3], normal: DVec3) -> Vec<DVec3> {
    let turn = if turned_area(other).dot(normal) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let mut rest = outline.to_vec();
    for (from, to) in edges(other) {
        let inward = (normal.cross(to - from) * turn).normalize_or_zero();
        if inward == DVec3::ZERO {
            continue;
        }
        rest = in_front(&rest, inward, inward.dot(from));
        if rest.len() < 3 {
            return Vec::new();
        }
    }
    rest
}

pub(crate) fn edges(outline: &[DVec3]) -> impl Iterator<Item = (DVec3, DVec3)> + '_ {
    let next = outline.iter().cycle().skip(1);
    outline.iter().copied().zip(next.copied())
}

/// A large square in the plane.
fn sheet(plane: &Plane, span: f64) -> Vec<DVec3> {
    let n = plane.normal;
    let up = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = up.cross(n).normalize_or_zero() * span;
    let v = n.cross(u);
    let middle = n * plane.distance;
    vec![
        middle - u - v,
        middle + u - v,
        middle + u + v,
        middle - u + v,
    ]
}

impl Cell {
    pub(crate) fn from_box(min: DVec3, max: DVec3) -> Self {
        let plane = |normal: DVec3, distance| Plane { normal, distance };
        let planes = [
            plane(DVec3::X, max.x),
            plane(-DVec3::X, -min.x),
            plane(DVec3::Y, max.y),
            plane(-DVec3::Y, -min.y),
            plane(DVec3::Z, max.z),
            plane(-DVec3::Z, -min.z),
        ];
        let side = |plane: &Plane| Side {
            plane: *plane,
            outline: cut_sheet(plane, planes.iter()),
        };
        Self {
            sides: planes.iter().map(side).collect(),
        }
    }

    /// Cuts the cell in two: what lies in front of the plane, and what lies behind it.
    pub(crate) fn split(self, normal: DVec3, distance: f64) -> (Option<Self>, Option<Self>) {
        let heights = self.sides.iter().flat_map(|s| &s.outline);
        let heights = heights.map(|p| normal.dot(*p) - distance);
        let (low, high) = heights.fold((0.0f64, 0.0f64), |(l, h), x| (l.min(x), h.max(x)));
        if low >= -ON_PLANE {
            return (Some(self), None);
        }
        if high <= ON_PLANE {
            return (None, Some(self));
        }
        let half = |normal: DVec3, distance: f64| {
            let mut sides: Vec<Side> = Vec::with_capacity(self.sides.len() + 1);
            for side in &self.sides {
                let outline = in_front(&side.outline, normal, distance);
                if outline.len() >= 3 && area(&outline) > ON_PLANE {
                    let plane = side.plane;
                    sides.push(Side { plane, outline });
                }
            }
            let plane = Plane {
                normal: -normal,
                distance: -distance,
            };
            let outline = cut_sheet(&plane, self.sides.iter().map(|s| &s.plane));
            if outline.len() >= 3 {
                sides.push(Side { plane, outline });
            }
            (sides.len() >= 4).then_some(Self { sides })
        };
        (half(normal, distance), half(-normal, -distance))
    }
}

/// The part of a plane inside all `others`.
fn cut_sheet<'a>(plane: &Plane, others: impl Iterator<Item = &'a Plane>) -> Vec<DVec3> {
    let mut outline = sheet(plane, 100_000.0);
    for other in others {
        if other.normal.dot(plane.normal) > 0.999_999 {
            continue;
        }
        outline = in_front(&outline, -other.normal, -other.distance);
        if outline.len() < 3 {
            return Vec::new();
        }
    }
    outline
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_box_keeps_its_surface() {
        let cell = Cell::from_box(DVec3::ZERO, DVec3::splat(64.0));
        let whole: f64 = cell.sides.iter().map(|s| area(&s.outline)).sum();
        assert!((whole - 6.0 * 64.0 * 64.0).abs() < 1e-6);
        let slant = DVec3::new(1.0, 0.0, 1.0).normalize();
        let (front, back) = cell.split(slant, slant.dot(DVec3::splat(32.0)));
        for half in [front.expect("front"), back.expect("back")] {
            assert_eq!(half.sides.len(), 5);
            for side in &half.sides {
                let on = |p: &DVec3| side.plane.signed_distance(*p).abs() < 1e-6;
                assert!(side.outline.iter().all(on));
            }
        }
    }

    #[test]
    fn overlap_does_not_depend_on_the_direction_of_the_corners() {
        let square = |x: f64| {
            [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
                .map(|(u, v)| DVec3::new(x + u, v, 5.0))
                .to_vec()
        };
        let mut turned = square(4.0);
        turned.reverse();
        for other in [square(4.0), turned] {
            assert!((area(&overlap(&square(0.0), &other, DVec3::Z)) - 60.0).abs() < 1e-6);
        }
    }
}
