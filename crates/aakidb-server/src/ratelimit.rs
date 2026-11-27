//! Pure-Rust per-caller token-bucket rate limiter for DoS protection.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
struct Bucket {
    tokens: f64,
    last_refill: Instant,
}

/// Thread-safe per-caller token-bucket rate limiter.
#[derive(Clone)]
pub struct RateLimiter {
    requests_per_sec: f64,
    burst: f64,
    buckets: Arc<Mutex<HashMap<[u8; 32], Bucket>>>,
}

impl RateLimiter {
    /// Creates a new rate limiter allowing `requests_per_sec` sustained with `burst` capacity.
    pub fn new(requests_per_sec: f64, burst: u32) -> Self {
        Self {
            requests_per_sec: requests_per_sec.max(0.1),
            burst: (burst.max(1)) as f64,
            buckets: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Attempts to consume 1 token for `caller_key` (hashed internally so secrets are never stored).
    ///
    /// Returns `Ok(())` if allowed, or `Err(retry_after_secs)` if rate-limited.
    pub fn check(&self, caller_key: &str) -> Result<(), u64> {
        let key_hash: [u8; 32] = Sha256::digest(caller_key.as_bytes()).into();
        let now = Instant::now();

        let Ok(mut map) = self.buckets.lock() else {
            return Ok(());
        };

        let bucket = map.entry(key_hash).or_insert_with(|| Bucket {
            tokens: self.burst,
            last_refill: now,
        });

        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        bucket.tokens = (bucket.tokens + elapsed * self.requests_per_sec).min(self.burst);
        bucket.last_refill = now;

        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            Ok(())
        } else {
            let deficit = 1.0 - bucket.tokens;
            let wait_secs = (deficit / self.requests_per_sec).ceil().max(1.0) as u64;
            Err(wait_secs)
        }
    }
}
