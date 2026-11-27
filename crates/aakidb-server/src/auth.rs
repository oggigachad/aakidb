//! Scoped Bearer API Key authentication & RBAC using Argon2id hashing and
//! constant-time digest verification (`subtle::ConstantTimeEq`).

use std::fmt;
use std::str::FromStr;

use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::Argon2;
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// Permission scope assigned to an API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Query and read-only history endpoints.
    Read,
    /// Ingest and delete endpoints (also implies `Read`).
    Write,
    /// Replay, diff, audit, explain, and integrity verification (also implies `Read`).
    Forensics,
    /// Full administrative access to all endpoints.
    Admin,
}

impl Role {
    /// Returns `true` if a caller holding `self` is permitted to access an endpoint requiring `required`.
    pub fn allows(self, required: Role) -> bool {
        match self {
            Role::Admin => true,
            Role::Write => matches!(required, Role::Write | Role::Read),
            Role::Forensics => matches!(required, Role::Forensics | Role::Read),
            Role::Read => matches!(required, Role::Read),
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read => f.write_str("read"),
            Self::Write => f.write_str("write"),
            Self::Forensics => f.write_str("forensics"),
            Self::Admin => f.write_str("admin"),
        }
    }
}

impl FromStr for Role {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read" => Ok(Self::Read),
            "write" => Ok(Self::Write),
            "forensics" => Ok(Self::Forensics),
            "admin" => Ok(Self::Admin),
            other => Err(format!(
                "invalid role '{other}' (expected read, write, forensics, or admin)"
            )),
        }
    }
}

#[derive(Clone)]
struct StoredKey {
    role: Role,
    /// Argon2id PHC hash string (plaintext key is never retained).
    argon2_phc: String,
    /// Fast SHA-256 digest checked in constant time before Argon2 verification.
    sha256_digest: [u8; 32],
}

/// In-memory store of hashed API keys (never stores plaintext secrets).
#[derive(Clone, Default)]
pub struct ApiKeyStore {
    keys: Vec<StoredKey>,
}

impl ApiKeyStore {
    /// Creates an empty [`ApiKeyStore`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if no API keys have been registered.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Hashes `plaintext_key` with Argon2id + SHA-256 and registers it under `role`.
    pub fn add_key(&mut self, role: Role, plaintext_key: &str) -> Result<(), String> {
        if plaintext_key.trim().is_empty() {
            return Err("API key must not be empty".to_string());
        }
        let salt = SaltString::generate(&mut OsRng);
        let phc = Argon2::default()
            .hash_password(plaintext_key.as_bytes(), &salt)
            .map_err(|e| format!("argon2 hashing failed: {e}"))?
            .to_string();

        let digest: [u8; 32] = Sha256::digest(plaintext_key.as_bytes()).into();
        self.keys.push(StoredKey {
            role,
            argon2_phc: phc,
            sha256_digest: digest,
        });
        Ok(())
    }

    /// Parses a `role:key` specification (e.g. `admin:my-secret-token`) and registers it.
    pub fn add_key_spec(&mut self, spec: &str) -> Result<(), String> {
        let (role_str, key_str) = spec
            .split_once(':')
            .ok_or_else(|| format!("invalid --api-key spec '{spec}'; expected 'role:key'"))?;
        let role = Role::from_str(role_str)?;
        self.add_key(role, key_str)
    }

    /// Verifies a Bearer token in constant time and returns its granted [`Role`].
    pub fn verify_token(&self, token: &str) -> Option<Role> {
        let candidate_digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();

        // Constant-time scan across all stored digests so timing does not leak key position.
        let mut matched_idx: Option<usize> = None;
        for (idx, stored) in self.keys.iter().enumerate() {
            if bool::from(stored.sha256_digest.ct_eq(&candidate_digest)) {
                matched_idx = Some(idx);
            }
        }

        let idx = matched_idx?;
        let stored = &self.keys[idx];
        let parsed = PasswordHash::new(&stored.argon2_phc).ok()?;
        Argon2::default()
            .verify_password(token.as_bytes(), &parsed)
            .ok()?;
        Some(stored.role)
    }
}

/// Authentication configuration for `aakidb-server`.
#[derive(Clone, Default)]
pub struct AuthConfig {
    /// Allows unauthenticated local access ONLY when bound to loopback (`127.0.0.1` / `::1`).
    pub dev_no_auth: bool,
    /// Registered hashed API keys.
    pub key_store: ApiKeyStore,
}

impl AuthConfig {
    /// Authorizes a request given its optional `Authorization` header value and required [`Role`].
    pub fn authorize(&self, auth_header: Option<&str>, required: Role) -> Result<(), AuthFailure> {
        if self.dev_no_auth {
            return Ok(());
        }

        let header = auth_header.ok_or(AuthFailure::MissingCredentials)?;
        let token = header
            .strip_prefix("Bearer ")
            .or_else(|| header.strip_prefix("bearer "))
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .ok_or(AuthFailure::InvalidCredentials)?;

        let granted = self
            .key_store
            .verify_token(token)
            .ok_or(AuthFailure::InvalidCredentials)?;

        if granted.allows(required) {
            Ok(())
        } else {
            Err(AuthFailure::InsufficientScope { granted, required })
        }
    }
}

/// Reason why a request failed authentication or authorization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthFailure {
    MissingCredentials,
    InvalidCredentials,
    InsufficientScope { granted: Role, required: Role },
}
