//! Vector quantization for similarity search.
//!
//! Compresses float vectors and searches them with approximate distance.
//! SIMD-accelerated (AVX2, NEON), pure Rust, no C dependencies.
//!
//! - [`BinaryQuantizer`] — 1 bit/dim, Hamming, 32x compression
//! - [`ScalarQuantizer`] — 8 bits/dim, L2, 4x compression
//! - [`ProductQuantizer`] — subspace k-means, up to 64x compression
//! - [`OpqQuantizer`] — learned rotation + PQ
//!
//! All implement [`Quantizer`].

pub mod bq;
pub mod distance;
pub mod error;
pub mod kmeans;
mod linalg;
pub mod opq;
mod ord;
pub mod pq;
pub mod quantizer;
pub mod simd;
pub mod sq;
mod topk;

pub use bq::{BinaryCodes, BinaryQuantizer};
pub use distance::Metric;
pub use error::{Result, VorqError};
pub use opq::{OpqConfig, OpqQuantizer};
pub use pq::{PqCodes, PqConfig, ProductQuantizer};
pub use quantizer::Quantizer;
pub use sq::{ScalarCodes, ScalarQuantizer};
