//! Plants forests, undergrowth and rocks where they belong: along the valley edges, on the
//! plateaus and at the foot of the cliffs. Routes, pads and both teams' sight lines stay equal.

use glam::DVec2;
use omni_map::{
    Entity, four_tier_fade_distances, is_foliage_model, is_tree_model, shadow_outlives_prop,
    tree_fade_distances,
};

use super::carve::Around;
use super::frame::{Frame, Symmetry, smooth};
use crate::archetypes::LandscapeArchetype;
use crate::ground_props::{GroundProps, Kit, Model};
use crate::heightfield::HeightField;
use crate::landscape::ResolvedPocket;
use crate::noise::SeededRng;

struct Planned<'a> {
    pos: DVec2,
    model: Model<'a>,
    yaw: f64,
    /// How deep the model stands in the ground.
    sink: f64,
    rank: u64,
}

pub(crate) struct Gardener<'a> {
    pub hf: &'a HeightField,
    pub around: &'a [Around],
    /// The ground was planned for two equal sides, not read from a picture.
    pub planned_ground: bool,
    pub archetype: LandscapeArchetype,
    /// Terrain seed (fairness and stands) and separate seed for the plants.
    pub terrain_seed: u64,
    pub seed: u64,
    pub scale: f64,
    pub water_z: Option<f64>,
    pub pockets: &'a [ResolvedPocket],
    /// Average distance between two trees in a dense forest.
    pub spacing_hu: f64,
    pub max_props: usize,
    pub props: &'a GroundProps,
}

impl<'a> Gardener<'a> {
    pub(crate) fn plant(&self) -> Vec<Entity> {
        let mut frame = Frame::new(
            self.archetype,
            self.hf.world_min,
            self.hf.world_max,
            self.terrain_seed,
        );
        frame.paired = self.planned_ground || self.is_fair(&frame);
        let kit = Kit::of(self.archetype, self.props);
        let mut rng = SeededRng::from_seed(self.seed, "omni-terrain-dressing");
        let mut planned = Vec::new();
        self.place_rocks(&frame, &kit, &mut rng, &mut planned);
        self.place_forests(&frame, &kit, &mut rng, &mut planned);
        self.place_beach(&frame, &kit, &mut rng, &mut planned);

        // Too many: thin out everywhere evenly instead of leaving one side bare.
        let twins = if frame.paired { 2 } else { 1 };
        let pairs = self.props.limit(self.max_props) / twins;
        if planned.len() > pairs {
            let mut ranks: Vec<u64> = planned.iter().map(|p| p.rank).collect();
            let (_, limit, _) = ranks.select_nth_unstable(pairs);
            let limit = *limit;
            planned.retain(|p| p.rank < limit);
        }
        let mut out = Vec::with_capacity(planned.len() * twins);
        for p in planned {
            let turn = match frame.symmetry {
                Symmetry::Point => 180.0,
                Symmetry::Mirror => 90.0,
            };
            let other = frame.partner(p.pos);
            let both = [(p.pos, p.yaw), (other, (p.yaw + turn) % 360.0)];
            for (pos, yaw) in both.into_iter().take(twins) {
                out.push(self.entity(out.len(), pos, yaw, p.model, p.sink));
            }
        }
        out
    }

    /// Whether both halves of the map have the same ground.
    fn is_fair(&self, frame: &Frame) -> bool {
        const GRID: usize = 24;
        let mut off = 0.0;
        for i in 0..GRID * GRID {
            let share = DVec2::new((i % GRID) as f64 + 0.5, (i / GRID) as f64 + 0.5);
            let p = frame.to_world(share / GRID as f64 * 2.0 - 1.0);
            let q = frame.partner(p);
            off += (self.hf.sample_height(p.x, p.y) - self.hf.sample_height(q.x, q.y)).abs();
        }
        off / ((GRID * GRID) as f64) < 24.0
    }

    /// Visits a jittered grid over the first team's half of the map (all of it when the halves
    /// differ).
    fn scan(
        &self,
        frame: &Frame,
        rng: &mut SeededRng,
        spacing: f64,
        mut visit: impl FnMut(&mut SeededRng, DVec2, Around, f64),
    ) {
        let span = self.hf.world_max - self.hf.world_min;
        let (cols, rows) = (
            (span.x / spacing).floor().max(1.0) as usize,
            (span.y / spacing).floor().max(1.0) as usize,
        );
        for r in 0..rows {
            for c in 0..cols {
                let p = self.hf.world_min
                    + DVec2::new(
                        (c as f64 + rng.next_range(0.08, 0.92)) * spacing,
                        (r as f64 + rng.next_range(0.08, 0.92)) * spacing,
                    );
                let n = frame.to_norm(p);
                // The other half is mirrored, a thin strip in between stays free of twins.
                if (frame.paired && n.x + n.y > -0.004) || n.x.abs().max(n.y.abs()) > 0.985 {
                    continue;
                }
                let slope = self.hf.sample_slope_deg(p.x, p.y);
                visit(rng, p, self.at(p), slope);
            }
        }
    }

    fn at(&self, p: DVec2) -> Around {
        let cell = self.hf.cell_size();
        let q = (p - self.hf.world_min) / cell;
        let gx = (q.x.round().max(0.0) as usize).min(self.hf.width - 1);
        let gy = (q.y.round().max(0.0) as usize).min(self.hf.height - 1);
        self.around[gy * self.hf.width + gx]
    }

    /// Dry, not on a lane, not on a pad.
    fn is_free(&self, p: DVec2, around: Around, radius: f64) -> bool {
        let dry = self
            .water_z
            .is_none_or(|w| self.hf.sample_height(p.x, p.y) > w + 28.0);
        dry && around.lane > radius.min(160.0) * 0.6 + 30.0
            && self.pockets.iter().all(|k| {
                let d = p.distance(DVec2::new(k.origin_hu[0], k.origin_hu[1]));
                d > k.radius_hu + radius.min(220.0)
            })
    }

    fn place_forests(
        &self,
        frame: &Frame,
        kit: &Kit<'a>,
        rng: &mut SeededRng,
        planned: &mut Vec<Planned<'a>>,
    ) {
        let k = self.scale.max(0.45);
        let sand_z = self.water_z.map(|w| w + 120.0);
        let (trees_f, bushes_f) = (
            self.props.trees.amount.factor(),
            self.props.bushes.amount.factor(),
        );
        self.scan(frame, rng, self.spacing_hu, |rng, p, a, slope| {
            let chance = rng.next_f64_unit();
            if slope > 31.0 || sand_z.is_some_and(|z| self.hf.sample_height(p.x, p.y) < z) {
                return;
            }
            // Forests hug the valley edges and cover the tops; the open middle stays clear.
            let edge = smooth(-1050.0 * k, -260.0 * k, a.valley);
            // Far behind the rim nobody sees them from the valley, so they would only cost frames.
            let top =
                smooth(220.0 * k, 480.0 * k, a.valley) * smooth(1900.0 * k, 900.0 * k, a.valley);
            let site = edge.max(top * 0.8);
            let stand = frame.noise(p, 2700.0 * k, 0x81, 3) * 0.5 + 0.5;
            let dense = smooth(1.0 - kit.forest, 1.26 - kit.forest, stand);
            let usual = site * (0.05 + 0.95 * dense);
            if chance >= usual * trees_f.max(bushes_f) {
                return;
            }
            let trees = if frame.noise(p, 4200.0 * k, 0x82, 2) > 0.28 {
                &kit.grove
            } else {
                &kit.trees
            };
            let tree = pick(rng, trees);
            if chance < usual * trees_f && self.is_free(p, a, tree.2) {
                planned.push(self.planned(rng, p, tree, slope));
            }
            if chance >= usual * bushes_f {
                return;
            }
            // Undergrowth in the shade of the trees.
            for _ in 0..(rng.next_range(0.35, 2.2) as usize) {
                let shrub = pick(rng, &kit.shrubs);
                let q =
                    p + DVec2::new(rng.next_range(-190.0, 190.0), rng.next_range(-190.0, 190.0));
                let slope = self.hf.sample_slope_deg(q.x, q.y);
                if slope < 34.0 && self.inside(frame, q) && self.is_free(q, self.at(q), shrub.2) {
                    planned.push(self.planned(rng, q, shrub, slope));
                }
            }
        });
    }

    fn place_rocks(
        &self,
        frame: &Frame,
        kit: &Kit<'a>,
        rng: &mut SeededRng,
        planned: &mut Vec<Planned<'a>>,
    ) {
        let k = self.scale.max(0.45);
        self.scan(frame, rng, self.spacing_hu * 1.9, |rng, p, a, slope| {
            let chance = rng.next_f64_unit();
            // Fallen rock lies where walls meet the valley floor.
            let foot =
                smooth(-300.0 * k, -40.0 * k, a.valley) * smooth(420.0 * k, 160.0 * k, a.valley);
            let field = smooth(0.25, 0.7, frame.noise(p, 1900.0 * k, 0x83, 2));
            let usual = foot * (0.18 + 0.72 * field) + 0.012;
            if slope > 44.0 || chance >= usual * self.props.rocks.amount.factor() {
                return;
            }
            let rock = pick(rng, &kit.rocks);
            if !self.is_free(p, a, rock.2) {
                return;
            }
            planned.push(self.planned(rng, p, rock, slope));
            for _ in 0..(rng.next_range(0.0, 3.0) as usize) {
                let small = kit.small_rock(rng.next_f64_unit() < 0.5);
                let reach = rock.2 * 0.7 + 90.0;
                let q =
                    p + DVec2::new(rng.next_range(-reach, reach), rng.next_range(-reach, reach));
                let slope = self.hf.sample_slope_deg(q.x, q.y);
                if slope < 40.0 && self.inside(frame, q) && self.is_free(q, self.at(q), small.2) {
                    planned.push(self.planned(rng, q, small, slope));
                }
            }
        });
    }

    fn place_beach(
        &self,
        frame: &Frame,
        kit: &Kit<'a>,
        rng: &mut SeededRng,
        planned: &mut Vec<Planned<'a>>,
    ) {
        let Some(water) = self.water_z.filter(|_| !kit.beach.is_empty()) else {
            return;
        };
        let limit = 0.42 * self.props.beach.amount.factor();
        self.scan(frame, rng, self.spacing_hu * 1.35, |rng, p, a, slope| {
            let height = self.hf.sample_height(p.x, p.y) - water;
            let chance = rng.next_f64_unit();
            if !(30.0..150.0).contains(&height) || slope > 20.0 || chance >= limit {
                return;
            }
            let model = pick(rng, &kit.beach);
            if self.is_free(p, a, model.2) {
                planned.push(self.planned(rng, p, model, slope));
            }
        });
    }

    fn inside(&self, frame: &Frame, p: DVec2) -> bool {
        let n = frame.to_norm(p);
        (!frame.paired || n.x + n.y < -0.004) && n.x.abs().max(n.y.abs()) < 0.985
    }

    fn planned(
        &self,
        rng: &mut SeededRng,
        pos: DVec2,
        model: Model<'a>,
        slope: f64,
    ) -> Planned<'a> {
        // On slopes models stand a little deeper, so no trunk or rock edge floats.
        let foot = if is_foliage_model(model.0) {
            14.0
        } else {
            model.2 * 0.32
        };
        Planned {
            pos,
            model,
            yaw: rng.next_range(0.0, 360.0),
            sink: 2.0 + foot * (slope / 45.0).min(1.0),
            rank: rng.next_u64(),
        }
    }

    fn entity(&self, index: usize, p: DVec2, yaw: f64, model: Model<'_>, sink: f64) -> Entity {
        let (path, skin, radius) = model;
        let z = self.hf.sample_height(p.x, p.y) - sink;
        let foliage = is_foliage_model(path);
        // Trees stop vehicles, and because forests close the horizon they stay visible much longer
        // than bushes.
        let tree = is_tree_model(path);
        let (fade_min, fade_max) = if tree {
            tree_fade_distances(radius)
        } else {
            four_tier_fade_distances(radius)
        };
        let mut ent = Entity::point(
            format!("e-tp{:02x}{index:05x}", self.seed & 0xff),
            "prop_static",
        )
        .with_property("model", path)
        .with_property("origin", format!("{:.1} {:.1} {:.1}", p.x, p.y, z))
        .with_property("angles", format!("0 {yaw:.1} 0"))
        .with_property("skin", skin.to_string())
        .with_property(
            "solid",
            if foliage && !tree {
                "0"
            } else if omni_map::model_lacks_vphysics(path) {
                "2"
            } else {
                "6"
            },
        )
        .with_property("fademindist", fade_min.to_string())
        .with_property("fademaxdist", fade_max.to_string());
        if shadow_outlives_prop(path, fade_max) {
            ent = ent.with_property("disableshadows", "1");
        }
        if foliage {
            // Hard Source rule: foliage must not shadow itself and must ignore normals.
            ent = ent
                .with_property("disableselfshadowing", "1")
                .with_property("ignorenormals", "1");
        }
        ent
    }
}

fn pick<'a>(rng: &mut SeededRng, models: &[Model<'a>]) -> Model<'a> {
    models[(rng.next_f64_unit() * models.len() as f64) as usize % models.len()]
}
