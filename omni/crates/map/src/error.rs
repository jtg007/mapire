use std::fmt;

/// Geometry construction, reconstruction, or convexity validation failure.
#[derive(Debug, Clone, PartialEq)]
pub enum GeometryError {
    /// A convex 3D block requires at least four bounding faces.
    TooFewFaces(usize),
    /// A plane normal was zero, non-finite, or collinear points were provided.
    DegeneratePlane,
    /// Bounding-box extents were non-finite or non-positive.
    DegenerateBounds,
    /// Half-space intersection was empty, unbounded, or left fewer than four valid faces.
    UnboundedOrEmpty,
    /// Resulting solid has zero or negative volume.
    ZeroVolume,
    /// Resulting polyhedron is not a closed manifold.
    OpenShell { open_edges: usize },
    /// Resulting polyhedron violates half-space convexity beyond tolerance.
    NonConvex { max_concavity_hu: f64 },
    /// Face index is out of range for the block's face list.
    InvalidFaceIndex { index: usize, face_count: usize },
    /// Resulting solid is smaller than 1 HU on all axes (micro-sliver).
    MicroSolid,
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewFaces(n) => {
                write!(f, "convex block requires at least 4 faces, got {n}")
            }
            Self::DegeneratePlane => {
                write!(f, "plane has a zero, collinear, or non-finite normal")
            }
            Self::DegenerateBounds => {
                write!(
                    f,
                    "bounding box must have finite, strictly positive extents"
                )
            }
            Self::UnboundedOrEmpty => {
                write!(
                    f,
                    "half-space intersection produced an empty or unbounded solid"
                )
            }
            Self::ZeroVolume => write!(f, "reconstructed solid has zero or non-positive volume"),
            Self::OpenShell { open_edges } => {
                write!(
                    f,
                    "reconstructed solid is not closed ({open_edges} open boundary edges)"
                )
            }
            Self::NonConvex { max_concavity_hu } => {
                write!(
                    f,
                    "reconstructed solid is not convex (max concavity {max_concavity_hu:.4} HU)"
                )
            }
            Self::InvalidFaceIndex { index, face_count } => {
                write!(
                    f,
                    "face index {index} is out of range (block has {face_count} faces)"
                )
            }
            Self::MicroSolid => {
                write!(
                    f,
                    "resulting solid is smaller than 1 HU on all axes (micro-sliver rejected)"
                )
            }
        }
    }
}

impl std::error::Error for GeometryError {}
