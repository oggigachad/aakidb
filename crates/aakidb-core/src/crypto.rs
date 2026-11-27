//! Pure-Rust at-rest AEAD encryption (`ChaCha20-Poly1305`) and automatic memory zeroization.
//!
//! When `AAKIDB_MASTER_KEY` is set (or a [`MasterKey`] is provided explicitly), aakiDB
//! encrypts vector payloads in `vectors.bin` and recorded query logs in `aakidb.redb`
//! using random 96-bit nonces prepended to the authenticated ciphertext.

use std::env;

use chacha20poly1305::aead::{Aead, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use rand::rngs::OsRng;
use rand::RngCore;
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::error::{AakiError, Result};

/// Environment variable checked for automatic at-rest encryption key loading.
pub const MASTER_KEY_ENV: &str = "AAKIDB_MASTER_KEY";

const NONCE_LEN: usize = 12;

/// 256-bit symmetric master key for ChaCha20-Poly1305 AEAD, automatically zeroized on drop.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct MasterKey {
    bytes: [u8; 32],
}

impl std::fmt::Debug for MasterKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MasterKey([REDACTED])")
    }
}

impl MasterKey {
    /// Creates a [`MasterKey`] from raw 32-byte key material.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self { bytes }
    }

    /// Parses a 64-character hex string into a 32-byte [`MasterKey`].
    ///
    /// If the input is not valid 64-char hex, returns [`AakiError::Crypto`].
    pub fn from_hex(hex_str: &str) -> Result<Self> {
        let trimmed = hex_str.trim();
        let decoded = hex::decode(trimmed)
            .map_err(|e| AakiError::Crypto(format!("invalid hex master key: {e}")))?;
        if decoded.len() != 32 {
            return Err(AakiError::Crypto(format!(
                "master key must be 32 bytes (64 hex chars), got {} bytes",
                decoded.len()
            )));
        }
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&decoded);
        Ok(Self { bytes })
    }

    /// Derives a 32-byte [`MasterKey`] from a passphrase string using SHA-256.
    ///
    /// Prefer [`MasterKey::from_hex`] with a high-entropy 256-bit key in production.
    pub fn from_passphrase(passphrase: &str) -> Result<Self> {
        if passphrase.trim().is_empty() {
            return Err(AakiError::Crypto("master key passphrase cannot be empty".to_string()));
        }
        let digest = Sha256::digest(passphrase.as_bytes());
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&digest);
        Ok(Self { bytes })
    }

    /// Loads a [`MasterKey`] from `AAKIDB_MASTER_KEY` if set in the environment.
    ///
    /// Accepts either a 64-char hex string (exact 256-bit key) or an arbitrary non-empty
    /// passphrase (SHA-256 derived).
    pub fn from_env() -> Result<Option<Self>> {
        match env::var(MASTER_KEY_ENV) {
            Ok(val) if !val.trim().is_empty() => {
                let trimmed = val.trim();
                if trimmed.len() == 64 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
                    Ok(Some(Self::from_hex(trimmed)?))
                } else {
                    Ok(Some(Self::from_passphrase(trimmed)?))
                }
            }
            _ => Ok(None),
        }
    }

    /// Encrypts `plaintext` with a fresh random 96-bit nonce and returns `nonce || ciphertext`.
    pub fn encrypt(&self, plaintext: &[u8]) -> Result<Vec<u8>> {
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&self.bytes));
        let mut nonce_bytes = [0u8; NONCE_LEN];
        OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = Nonce::from_slice(&nonce_bytes);

        let ciphertext = cipher
            .encrypt(nonce, plaintext)
            .map_err(|_| AakiError::Crypto("AEAD encryption failed".to_string()))?;

        let mut out = Vec::with_capacity(NONCE_LEN + ciphertext.len());
        out.extend_from_slice(&nonce_bytes);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    /// Decrypts a `nonce || ciphertext` blob produced by [`MasterKey::encrypt`].
    pub fn decrypt(&self, blob: &[u8]) -> Result<Vec<u8>> {
        if blob.len() < NONCE_LEN + 16 {
            return Err(AakiError::Crypto(
                "encrypted payload is truncated or malformed".to_string(),
            ));
        }
        let (nonce_bytes, ciphertext) = blob.split_at(NONCE_LEN);
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&self.bytes));
        let nonce = Nonce::from_slice(nonce_bytes);

        cipher.decrypt(nonce, ciphertext).map_err(|_| {
            AakiError::Crypto(
                "AEAD decryption failed (wrong AAKIDB_MASTER_KEY or tampered ciphertext)"
                    .to_string(),
            )
        })
    }
}
