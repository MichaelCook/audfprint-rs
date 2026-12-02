//! Rust rewrite of audfprint: audio fingerprinting for podcast ad detection.
//!
//! A faithful port of the Python audfprint analysis pipeline
//! (STFT, peak picking, landmark hashes), so podcast tracks can be
//! fingerprinted without the Python runtime.

pub mod analyze;
pub mod decode;
pub mod r#match;
pub mod stft;
pub mod store;
