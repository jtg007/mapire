use std::fmt;
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use omni_map::GeometryError;

/// Errors produced by GPU initialization, mesh building, or offscreen capture in `omni-view`.
#[derive(Debug, Clone, PartialEq)]
pub enum ViewError {
    /// No compatible GPU adapter was found by `wgpu`.
    NoGpuAdapter,
    /// Requesting a logical `wgpu::Device` failed.
    DeviceRequest(String),
    /// Mapping a GPU readback buffer failed.
    BufferMap(String),
    /// Requested render dimensions or pixel buffer size are invalid.
    InvalidDimensions { width: u32, height: u32 },
    /// Canonical `omni-map` geometry reconstruction error.
    Geometry(GeometryError),
    /// General rendering or encoding error.
    Render(String),
}

impl fmt::Display for ViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoGpuAdapter => write!(f, "no compatible wgpu GPU adapter available"),
            Self::DeviceRequest(msg) => write!(f, "wgpu device request failed: {msg}"),
            Self::BufferMap(msg) => write!(f, "wgpu readback buffer map failed: {msg}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid viewport/image dimensions: {width}x{height}")
            }
            Self::Geometry(err) => write!(f, "map geometry error: {err}"),
            Self::Render(msg) => write!(f, "render error: {msg}"),
        }
    }
}

impl std::error::Error for ViewError {}

impl From<GeometryError> for ViewError {
    fn from(value: GeometryError) -> Self {
        Self::Geometry(value)
    }
}

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Minimal pure-`std` single-future executor for `wgpu` adapter/device requests.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}
