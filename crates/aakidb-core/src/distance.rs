//! Portable, pure-Rust SIMD distance metrics for vector similarity search.
//!
//! Uses [`wide::f32x8`] so vectorized loops compile cleanly on x86_64, ARM64
//! (Apple Silicon & Linux aarch64), Windows, Linux, and macOS with zero C/C++
//! dependencies and zero `unsafe` code.
//!
//! All metrics follow the **lower-is-closer** distance convention:
//! - **Cosine**: `1.0 - cos(a, b)` in `[0.0, 2.0]` (0 = identical direction).
//! - **L2 (Euclidean)**: `sqrt(sum((a_i - b_i)^2))` in `[0.0, +inf)` (0 = identical).
//! - **DotProduct**: `-dot(a, b)` so higher inner products yield smaller distances.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use wide::f32x8;

use crate::error::{AakiError, Result};

/// Trait implemented by all vector distance metrics.
pub trait DistanceMetric: Send + Sync {
    /// Human-readable canonical metric name.
    fn name(&self) -> &'static str;

    /// Computes the distance between two equal-length vectors.
    ///
    /// Lower values always indicate closer / more similar vectors.
    fn distance(&self, a: &[f32], b: &[f32]) -> Result<f32>;
}

/// Built-in distance metrics supported by aakiDB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    /// Cosine distance (`1.0 - cosine_similarity`).
    #[default]
    Cosine,
    /// Euclidean (L2) distance.
    L2,
    /// Negative dot product (`-dot(a, b)`), so lower is more similar.
    DotProduct,
}

impl fmt::Display for MetricKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for MetricKind {
    type Err = AakiError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cosine" | "cos" => Ok(Self::Cosine),
            "l2" | "euclidean" => Ok(Self::L2),
            "dot" | "dot_product" | "ip" | "inner_product" => Ok(Self::DotProduct),
            other => Err(AakiError::InvalidMetric(other.to_string())),
        }
    }
}

impl DistanceMetric for MetricKind {
    fn name(&self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::L2 => "l2",
            Self::DotProduct => "dot",
        }
    }

    fn distance(&self, a: &[f32], b: &[f32]) -> Result<f32> {
        validate_pair(a, b)?;
        let d = match self {
            Self::Cosine => cosine_distance_simd(a, b),
            Self::L2 => l2_distance_simd(a, b),
            Self::DotProduct => -dot_product_simd(a, b),
        };
        Ok(d)
    }
}

/// Validates that both vectors are non-empty and share the same dimensionality.
#[inline]
fn validate_pair(a: &[f32], b: &[f32]) -> Result<()> {
    if a.is_empty() || b.is_empty() {
        return Err(AakiError::EmptyVector);
    }
    if a.len() != b.len() {
        return Err(AakiError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(())
}

/// Computes the inner (dot) product of two equal-length slices using portable 8-lane SIMD.
#[inline]
pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    let mut acc = f32x8::ZERO;
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        let va = f32x8::from([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let vb = f32x8::from([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        acc += va * vb;
    }

    let mut sum = acc.reduce_add();
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

/// Computes squared Euclidean (L2²) distance using portable 8-lane SIMD.
#[inline]
pub fn l2_squared_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    let mut acc = f32x8::ZERO;
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        let va = f32x8::from([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let vb = f32x8::from([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        let diff = va - vb;
        acc += diff * diff;
    }

    let mut sum = acc.reduce_add();
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        let diff = x - y;
        sum += diff * diff;
    }
    sum.max(0.0)
}

/// Computes Euclidean (L2) distance using portable 8-lane SIMD.
#[inline]
pub fn l2_distance_simd(a: &[f32], b: &[f32]) -> f32 {
    l2_squared_simd(a, b).sqrt()
}

/// Computes Cosine distance (`1.0 - cosine_similarity`) in a single SIMD pass.
///
/// If either vector has zero norm, returns `1.0` (maximum orthogonal distance) rather than `NaN`.
#[inline]
pub fn cosine_distance_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    let mut acc_dot = f32x8::ZERO;
    let mut acc_na = f32x8::ZERO;
    let mut acc_nb = f32x8::ZERO;

    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        let va = f32x8::from([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let vb = f32x8::from([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        acc_dot += va * vb;
        acc_na += va * va;
        acc_nb += vb * vb;
    }

    let mut dot = acc_dot.reduce_add();
    let mut norm_a = acc_na.reduce_add();
    let mut norm_b = acc_nb.reduce_add();

    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    let denom = (norm_a * norm_b).sqrt();
    if denom == 0.0 {
        return 1.0;
    }

    let sim = (dot / denom).clamp(-1.0, 1.0);
    (1.0 - sim).max(0.0)
}
