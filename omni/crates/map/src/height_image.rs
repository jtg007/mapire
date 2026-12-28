//! A grid of heights that can be read between its points and brought to another size.

/// Row-major grid of values; row 0 is the south edge, like everywhere in the terrain code.
#[derive(Debug, Clone, PartialEq)]
pub struct HeightImage {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f64>,
}

impl HeightImage {
    pub fn new(width: usize, height: usize, values: Vec<f64>) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!("grid {width}x{height} is smaller than 2x2"));
        }
        if width.checked_mul(height) != Some(values.len()) {
            return Err(format!(
                "grid {width}x{height} needs {} values, got {}",
                width.saturating_mul(height),
                values.len()
            ));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("grid contains a value that is no number".to_owned());
        }
        Ok(Self {
            width,
            height,
            values,
        })
    }

    fn row(&self, y: usize) -> &[f64] {
        &self.values[y * self.width..(y + 1) * self.width]
    }

    /// Reads the grid at `u`, `v` in `0..=1`. The curve between the points is smooth and never
    /// goes above or below its neighbors, so plateaus stay level and coarse grids get no ripples.
    pub fn sample(&self, u: f64, v: f64) -> f64 {
        let (x, tx) = cell(u, self.width);
        let (y, ty) = cell(v, self.height);
        let mut across = [0.0; 4];
        for (i, slot) in across.iter_mut().enumerate() {
            let row = self.row((y + i).saturating_sub(1).min(self.height - 1));
            let at = |k: usize| row[(x + k).saturating_sub(1).min(self.width - 1)];
            *slot = smooth_step([at(0), at(1), at(2), at(3)], tx);
        }
        smooth_step(across, ty)
    }

    /// The same picture with another number of points: in between smooth, and averaged where
    /// several points fall onto one, so that no single point decides.
    pub fn resized(&self, width: usize, height: usize) -> Self {
        let (width, height) = (width.max(2), height.max(2));
        let image = if width < self.width || height < self.height {
            self.averaged(width.min(self.width), height.min(self.height))
        } else {
            self.clone()
        };
        if (image.width, image.height) == (width, height) {
            return image;
        }
        let share = |i: usize, n: usize| i as f64 / (n - 1) as f64;
        let values = (0..width * height)
            .map(|i| image.sample(share(i % width, width), share(i / width, height)))
            .collect();
        Self {
            width,
            height,
            values,
        }
    }

    fn averaged(&self, width: usize, height: usize) -> Self {
        let columns = weights(self.width, width);
        let rows = weights(self.height, height);
        let mut half = vec![0.0; width * self.height];
        for y in 0..self.height {
            let row = self.row(y);
            for (x, w) in columns.iter().enumerate() {
                half[y * width + x] = w.iter().map(|(i, share)| row[*i] * share).sum();
            }
        }
        let mut values = vec![0.0; width * height];
        for (y, w) in rows.iter().enumerate() {
            for x in 0..width {
                values[y * width + x] = w.iter().map(|(i, s)| half[*i * width + x] * s).sum();
            }
        }
        Self {
            width,
            height,
            values,
        }
    }
}

/// Points of the old row that make up each point of the new one, nearer ones count more.
fn weights(from: usize, to: usize) -> Vec<Vec<(usize, f64)>> {
    let step = (from - 1) as f64 / (to - 1) as f64;
    (0..to)
        .map(|i| {
            let center = i as f64 * step;
            let first = (center - step).ceil().max(0.0) as usize;
            let last = ((center + step).floor() as usize).min(from - 1);
            let mut w: Vec<(usize, f64)> = (first..=last)
                .map(|k| (k, 1.0 - (k as f64 - center).abs() / step.max(1.0)))
                .filter(|(_, share)| *share > 1e-9)
                .collect();
            let sum: f64 = w.iter().map(|(_, share)| share).sum();
            for (_, share) in &mut w {
                *share /= sum;
            }
            w
        })
        .collect()
}

fn cell(share: f64, count: usize) -> (usize, f64) {
    let at = share.clamp(0.0, 1.0) * (count - 1) as f64;
    let i = (at.floor() as usize).min(count - 2);
    (i, at - i as f64)
}

/// Curve from `p[1]` to `p[2]` without overshoot (monotone cubic Hermite).
fn smooth_step(p: [f64; 4], t: f64) -> f64 {
    let rise = p[2] - p[1];
    let slope = |before: f64, after: f64| {
        if before * after <= 0.0 {
            0.0
        } else {
            let mean = (before + after) * 0.5;
            mean.signum() * mean.abs().min(3.0 * before.abs().min(after.abs()))
        }
    };
    let (m1, m2) = (slope(p[1] - p[0], rise), slope(rise, p[3] - p[2]));
    let (t2, t3) = (t * t, t * t * t);
    p[1] + (t3 - 2.0 * t2 + t) * m1 + (3.0 * t2 - 2.0 * t3) * rise + (t3 - t2) * m2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_its_points_and_stays_between_them() {
        let img = HeightImage::new(4, 2, vec![0., 0., 100., 100., 0., 0., 100., 100.]).unwrap();
        assert_eq!(img.resized(4, 2), img);
        let fine = img.resized(31, 11);
        assert!(fine.values.iter().all(|v| (0.0..=100.0).contains(v)));
        for (i, want) in [0.0, 0.0, 100.0, 100.0].iter().enumerate() {
            assert!((fine.values[i * 10] - want).abs() < 1e-9);
        }
        // Level parts stay level right up to the slope.
        assert!(fine.values[..10].iter().all(|v| v.abs() < 1e-9));
    }

    #[test]
    fn shrinking_averages_and_keeps_level_ground() {
        let level = HeightImage::new(65, 65, vec![7.0; 65 * 65]).unwrap();
        assert!(
            level
                .resized(9, 9)
                .values
                .iter()
                .all(|v| (v - 7.0).abs() < 1e-9)
        );
        let stripes = (0..65 * 65).map(|i| f64::from(i % 65 % 2) * 10.0);
        let small = HeightImage::new(65, 65, stripes.collect())
            .unwrap()
            .resized(9, 9);
        assert!((small.values[40] - 5.0).abs() < 1.0, "{}", small.values[40]);
    }
}
