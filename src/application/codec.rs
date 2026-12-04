//! Application commands — compress, decompress, hybrid-eval, baseline, cm-eval.

use std::borrow::Cow;

use crate::domain::error::{AzError, AzResult, parse_arg, next_arg, validate_u32_size};
use crate::domain::tensor::{softmax_into, entropy_from_logits};
use crate::domain::cm_ensemble::CmEnsemble;
use crate::domain::coder::{Cdf, CoderKind, StreamDecoder, StreamEncoder};
use crate::domain::crc32;
use crate::application::model_loader;
use crate::application::telemetry::{JsonLogger, LogSnapshot, PhaseTimer};
use crate::domain::backbone::{Backbone, BackboneState, BackendTokenizer, BackboneChoice, WeightProfile};
use crate::domain::fmath::NumericContract;
use crate::domain::quant::QuantPolicy;

/// Format magic (first four bytes). RDKT replaced the working name AZTH on 2026-11-16; the
/// version numbering continues, so RDKT starts at v5 with the layout of AZTH v5.
pub const FORMAT_MAGIC: &[u8; 4] = b"RDKT";
/// Legacy magic: archives written before the rename (v2-v5). Read-only.
pub const LEGACY_MAGIC: &[u8; 4] = b"AZTH";
/// v3 magic (legacy AZTH) — kept for backward-compat parsing and tests.
#[cfg(test)]
const MAGIC_V3: &[u8; 8] = b"AZTH\x03\x00\x00\x00";
pub const MAGIC_V4: &[u8; 8] = b"AZTH\x04\x00\x00\x00";
/// v5 (R-099): v4 + 1-byte PROFILE after FLAGS. Always written since R-104 F1
/// (PROFILE carries the numeric contract); v4 is read-only (legacy contract).
pub const MAGIC_V5: &[u8; 8] = b"RDKT\x05\x00\x00\x00";
pub const HEADER_SIZE: usize = 28; // v2/v3: 8 magic + 4 total_bytes + 4 token_count + 12 hp
pub const V4_HEADER_BASE: usize = 13; // v4: 8 magic + 4 total_bytes + 1 flags
pub const V5_HEADER_BASE: usize = 14; // v5: v4 base + 1 profile
/// v5 PROFILE byte: bits 0-3 = weight quant code (0=F32, 1=Q8, 2=Q6 reserved),
/// bits 4-5 = NUMERIC_CONTRACT (0=legacy libm, 1=fmath-v1, 2=fma-v1 (R-107, Mamba
/// family only), 3 reserved; R-104), bit 6 = RESET_PERIOD field present (R-108: one
/// RESET_LOG2 byte follows PROFILE), bit 7 = WIDE_CODER (R-124: 64-bit range coder and a
/// CDF total of 2^28; clear = the 32-bit coder with a CDF total of 2^24).
pub const V5_PROFILE_QUANT_MASK: u8 = 0x0F;
/// R-108: PROFILE bit 6 — a 1-byte RESET_LOG2 follows; the backbone state is zeroed every
/// 2^RESET_LOG2 forwards. Pre-R-108 decoders reject it up front ("reserved bits set").
pub const V5_PROFILE_RESET_FLAG: u8 = 0x40;
/// R-124: PROFILE bit 7 — the stream is coded with `CoderKind::Range64`. Always set by the
/// encoder; pre-R-124 decoders reject it up front as a reserved bit.
pub const V5_PROFILE_WIDE_CODER: u8 = 0x80;
/// Valid RESET_LOG2 range: 2^8 = 256 .. 2^20 = 1M forwards.
pub const RESET_LOG2_MIN: u8 = 8;
pub const RESET_LOG2_MAX: u8 = 20;
/// Default period for the Mamba family: 4096 forwards (measured 2026-11-10: enwik8 100 KB
/// 1.6327 -> 0.9950 bpb; 8192 gives 0.9968). Inputs under ~16 KB never trigger a reset, so
/// the 10 KB references keep their coded stream (+1 header byte).
pub const DEFAULT_RESET_LOG2: u8 = 12;
pub const V5_PROFILE_QUANT_Q6_RESERVED: u8 = 2;
pub const V5_PROFILE_CONTRACT_SHIFT: u8 = 4;
pub const V5_PROFILE_CONTRACT_MASK: u8 = 0x30;
pub const CRC_SIZE: usize = 4; // CRC-32 appended after STREAM (v3+ only)
pub const V4_FLAG_CUSTOM_HP: u8 = 0x01;
pub const V4_FLAG_EMB_SURGERY: u8 = 0x02;
pub const V4_FLAG_E8E9: u8 = 0x04;
pub const V4_FLAG_SHUFFLE: u8 = 0x08;
pub const V4_FLAG_DELTA: u8 = 0x10;
pub const V4_FLAG_ADAPTIVE_SKIP: u8 = 0x20;
pub const V4_FLAG_BACKBONE: u8 = 0x40;
pub const V4_FLAG_ENHANCED_CM: u8 = 0x80;
pub const DEFAULT_BIAS_LR: f32 = 0.30;
pub const DEFAULT_NGRAM_SCALE: f32 = 0.50;
pub const DEFAULT_MIX_ETA: f32 = 0.01;

/// Emb-surgery method enum for header encoding (R-010).
/// 0 = none, 1 = center (+ alpha f32), 2 = norm, 3 = spread.
pub const EMB_METHOD_NONE: u8 = 0;
pub const EMB_METHOD_CENTER: u8 = 1;
pub const EMB_METHOD_NORM: u8 = 2;
pub const EMB_METHOD_SPREAD: u8 = 3;
pub const EMB_SURGERY_BYTES: usize = 5; // 1B method + 4B alpha

/// Parse emb-surgery CLI string into (method_byte, alpha).
pub fn parse_emb_surgery_str(s: &str) -> (u8, f32) {
    if s.is_empty() {
        return (EMB_METHOD_NONE, 0.0);
    }
    if s == "norm" {
        return (EMB_METHOD_NORM, 0.0);
    }
    if s == "spread" {
        return (EMB_METHOD_SPREAD, 0.0);
    }
    if s.starts_with("center") {
        let alpha_str = &s["center".len()..];
        let alpha: f32 = if alpha_str.is_empty() {
            0.3
        } else {
            alpha_str.parse().unwrap_or(0.3)
        };
        return (EMB_METHOD_CENTER, alpha);
    }
    // Unknown method — treat as none (analyze is read-only, not stored)
    (EMB_METHOD_NONE, 0.0)
}

/// Reconstruct emb-surgery CLI string from header (method_byte, alpha).
pub fn emb_surgery_to_string(method: u8, alpha: f32) -> String {
    match method {
        EMB_METHOD_CENTER => format!("center{}", alpha),
        EMB_METHOD_NORM => "norm".to_string(),
        EMB_METHOD_SPREAD => "spread".to_string(),
        _ => String::new(),
    }
}

/// Parsed header info — works for v2, v3, and v4.
pub struct HeaderInfo {
    pub version: u8,
    pub total_bytes: usize,
    pub token_count: Option<usize>, // None for v4
    pub bias_lr: f32,
    pub ngram_scale: f32,
    pub mix_eta: f32,
    pub emb_surgery: String, // empty = none, "center0.3", "norm", "spread"
    pub e8e9: bool,              // true = E8E9 preprocessing was applied (R-027)
    pub shuffle_stride: u8,      // 0 = no shuffle, 2/4/8 = byte-plane shuffle stride (R-029)
    pub delta_stride: u8,        // 0 = no delta, 1+ = delta coding stride (R-030)
    pub skip_threshold: u8,      // 0 = disabled, 1-99 = adaptive RWKV skip threshold % (R-033)
    pub backbone: BackboneChoice, // R-039: which backbone was used
    pub enhanced_cm: bool,       // R-043/R-044: entropy-adaptive mixer + SegmentModel
    pub profile: WeightProfile,  // R-099: Mamba weight profile (v5 PROFILE; F32 for v2-v4)
    pub numeric_contract: NumericContract, // R-104: v5 PROFILE bits 4-5; legacy for v2-v4
    pub reset_log2: u8,          // R-108: backbone state reset every 2^n forwards (0 = never)
    pub coder: CoderKind,        // R-124: v5 PROFILE bit 7; the 32-bit coder for everything older
    pub header_size: usize,
}

impl HeaderInfo {
    /// R-108: reset period in forwards (0 = never).
    pub fn reset_every(&self) -> u64 {
        reset_every_from_log2(self.reset_log2)
    }
}

/// 2^log2 forwards, or 0 for "never".
pub fn reset_every_from_log2(log2: u8) -> u64 {
    if log2 == 0 { 0 } else { 1u64 << log2 }
}

/// R-108: the period written for a backbone. The Mamba family — CPU and the GPU plugin, which
/// hosts the same Mamba-130M — drifts with length and gets `DEFAULT_RESET_LOG2` unless
/// `--reset-every` says otherwise; RWKV never resets.
pub fn default_reset_log2(backbone: BackboneChoice) -> u8 {
    if resets_with_length(backbone) { DEFAULT_RESET_LOG2 } else { 0 }
}

/// Backbones subject to the R-108 periodic reset (Mamba family on CPU or via the GPU plugin).
fn resets_with_length(backbone: BackboneChoice) -> bool {
    is_mamba_family(backbone) || backbone == BackboneChoice::Plugin
}

/// Parse `--reset-every <N>`: 0 = never, otherwise a power of two in 256..=1048576.
pub fn parse_reset_every(s: &str) -> AzResult<u8> {
    let bad = |v: &str| AzError::Parse { context: "--reset-every".into(), value: v.to_string() };
    let n: u64 = s.trim().parse().map_err(|_| bad(s))?;
    if n == 0 {
        return Ok(0);
    }
    if !n.is_power_of_two() {
        return Err(bad(&format!("{} (must be 0 or a power of two)", s)));
    }
    let log2 = n.trailing_zeros() as u8;
    if !(RESET_LOG2_MIN..=RESET_LOG2_MAX).contains(&log2) {
        return Err(bad(&format!("{} (must be 0 or between 256 and 1048576)", s)));
    }
    Ok(log2)
}

/// Validate a RESET_LOG2 byte read from a header.
fn check_reset_log2(log2: u8) -> AzResult<u8> {
    if log2 == 0 || !(RESET_LOG2_MIN..=RESET_LOG2_MAX).contains(&log2) {
        return Err(AzError::Format(format!(
            "RDKT v5 RESET_LOG2 out of range: {} (expected {}..={})", log2, RESET_LOG2_MIN, RESET_LOG2_MAX
        )));
    }
    Ok(log2)
}

/// Validate the magic bytes. Returns format version: 5 for RDKT, 2 to 5 for legacy AZTH.
pub fn validate_magic(data: &[u8]) -> AzResult<u8> {
    if data.len() < 8 {
        return Err(AzError::Format(format!(
            "invalid RDKT file (too short: {} bytes)", data.len()
        )));
    }
    let legacy = &data[..4] == LEGACY_MAGIC;
    if !legacy && &data[..4] != FORMAT_MAGIC {
        return Err(AzError::Format(format!(
            "invalid RDKT file (bad magic: {:?})", &data[..4]
        )));
    }
    let version = data[4];
    if !legacy && version < 5 {
        return Err(AzError::Format(format!(
            "unsupported RDKT version {} (RDKT starts at 5; versions 2 to 4 exist only as legacy AZTH)", version
        )));
    }
    let min_size = match version {
        2 | 3 => HEADER_SIZE,
        4 => V4_HEADER_BASE,
        5 => V5_HEADER_BASE,
        _ => return Err(AzError::Format(format!(
            "unsupported RDKT version {} (expected 2, 3, 4 or 5)", version
        ))),
    };
    if data.len() < min_size {
        return Err(AzError::Format(format!(
            "invalid RDKT v{} (too short: {} < {})", version, data.len(), min_size
        )));
    }
    Ok(version)
}

/// Check if hyperparameters are the defaults (exact f32 bit comparison).
pub fn uses_default_hp(bias_lr: f32, ngram_scale: f32, mix_eta: f32) -> bool {
    bias_lr.to_bits() == DEFAULT_BIAS_LR.to_bits()
        && ngram_scale.to_bits() == DEFAULT_NGRAM_SCALE.to_bits()
        && mix_eta.to_bits() == DEFAULT_MIX_ETA.to_bits()
}

/// Decode the v5 PROFILE byte (R-099 quant, R-104 numeric contract). Bits 6 (RESET_PERIOD)
/// and 7 (WIDE_CODER) are read by `parse_header`; since R-124 no bit is reserved.
/// Rejects unknown quant codes and unknown numeric contracts,
/// so an unsupported archive fails while parsing, before any model load.
pub fn parse_profile_byte(b: u8) -> AzResult<(WeightProfile, NumericContract)> {
    let contract_code = (b & V5_PROFILE_CONTRACT_MASK) >> V5_PROFILE_CONTRACT_SHIFT;
    let contract = NumericContract::from_header_code(contract_code).ok_or_else(|| {
        AzError::Format(format!(
            "RDKT v5 numeric contract {} not supported by this build (known: 0 = legacy libm, \
             1 = fmath-v1, 2 = fma-v1); a newer Redukt is required to decode this archive", contract_code
        ))
    })?;
    let code = b & V5_PROFILE_QUANT_MASK;
    let profile = WeightProfile::from_header_code(code).ok_or_else(|| {
        let what = if code == V5_PROFILE_QUANT_Q6_RESERVED { "Q6 (reserved)" } else { "unknown" };
        AzError::Format(format!(
            "RDKT v5 weight profile code {} = {} — not supported by this build", code, what
        ))
    })?;
    Ok((profile, contract))
}

/// Encode the v5 PROFILE byte: quant code | numeric contract << 4 (R-104).
pub fn profile_byte(profile: WeightProfile, contract: NumericContract) -> u8 {
    profile.header_code() | (contract.header_code() << V5_PROFILE_CONTRACT_SHIFT)
}

/// Parse header for any RDKT version (v2-v5). Assumes validate_magic passed.
pub fn parse_header(data: &[u8]) -> AzResult<HeaderInfo> {
    let version = data[4];
    match version {
        2 | 3 => {
            let total_bytes = u32::from_le_bytes(
                [data[8], data[9], data[10], data[11]]
            ) as usize;
            let token_count = u32::from_le_bytes(
                [data[12], data[13], data[14], data[15]]
            ) as usize;
            let (bias_lr, ngram_scale, mix_eta) = parse_hyperparams(data)?;
            Ok(HeaderInfo {
                version, total_bytes,
                token_count: Some(token_count),
                bias_lr, ngram_scale, mix_eta,
                emb_surgery: String::new(),
                e8e9: false, shuffle_stride: 0, delta_stride: 0,
                skip_threshold: 0,
                backbone: BackboneChoice::Rwkv,
                enhanced_cm: false,
                profile: WeightProfile::F32,
                numeric_contract: NumericContract::LegacyLibm,
                reset_log2: 0,
                coder: CoderKind::Range32,
                header_size: HEADER_SIZE,
            })
        }
        4 | 5 => {
            let total_bytes = u32::from_le_bytes(
                [data[8], data[9], data[10], data[11]]
            ) as usize;
            let flags = data[12];
            let known = V4_FLAG_CUSTOM_HP | V4_FLAG_EMB_SURGERY | V4_FLAG_E8E9
                | V4_FLAG_SHUFFLE | V4_FLAG_DELTA | V4_FLAG_ADAPTIVE_SKIP
                | V4_FLAG_BACKBONE | V4_FLAG_ENHANCED_CM;
            let reserved = flags & !known;
            if reserved != 0 {
                return Err(AzError::Format(format!(
                    "RDKT v{} unknown flags: 0x{:02X}", version, reserved
                )));
            }
            // v5: PROFILE byte right after FLAGS (R-099/R-104).
            // v4 has no PROFILE: F32 weights and the legacy (libm) numeric contract.
            let (profile, numeric_contract, mut offset) = if version == 5 {
                let (p, c) = parse_profile_byte(data[13])?;
                (p, c, V5_HEADER_BASE)
            } else {
                (WeightProfile::F32, NumericContract::LegacyLibm, V4_HEADER_BASE)
            };
            let coder = if version == 5 && data[13] & V5_PROFILE_WIDE_CODER != 0 {
                CoderKind::Range64
            } else {
                CoderKind::Range32
            };
            // R-108: RESET_LOG2 right after PROFILE when PROFILE bit 6 is set.
            let reset_log2 = if version == 5 && data[13] & V5_PROFILE_RESET_FLAG != 0 {
                if data.len() < offset + 1 {
                    return Err(AzError::Format(format!(
                        "RDKT v5 RESET_LOG2 truncated: {} < {}", data.len(), offset + 1
                    )));
                }
                let l = check_reset_log2(data[offset])?;
                offset += 1;
                l
            } else {
                0
            };

            // Parse custom hyperparameters (flag 0x01)
            let (bias_lr, ngram_scale, mix_eta) = if flags & V4_FLAG_CUSTOM_HP != 0 {
                if data.len() < offset + 12 {
                    return Err(AzError::Format(format!(
                        "RDKT v{} custom HP truncated: {} < {}",
                        version, data.len(), offset + 12
                    )));
                }
                let o = offset;
                let bl = f32::from_le_bytes(
                    [data[o], data[o+1], data[o+2], data[o+3]]
                );
                let ns = f32::from_le_bytes(
                    [data[o+4], data[o+5], data[o+6], data[o+7]]
                );
                let me = f32::from_le_bytes(
                    [data[o+8], data[o+9], data[o+10], data[o+11]]
                );
                for (name, val) in [
                    ("bias_lr", bl), ("ngram_scale", ns), ("mix_eta", me),
                ] {
                    if !val.is_finite() {
                        return Err(AzError::Format(format!(
                            "invalid hyperparameter {}={} (NaN or Inf)", name, val
                        )));
                    }
                }
                offset += 12;
                (bl, ns, me)
            } else {
                (DEFAULT_BIAS_LR, DEFAULT_NGRAM_SCALE, DEFAULT_MIX_ETA)
            };

            // Parse emb-surgery (flag 0x02, R-010)
            let emb_surgery = if flags & V4_FLAG_EMB_SURGERY != 0 {
                if data.len() < offset + EMB_SURGERY_BYTES {
                    return Err(AzError::Format(format!(
                        "RDKT v{} emb-surgery truncated: {} < {}",
                        version, data.len(), offset + EMB_SURGERY_BYTES
                    )));
                }
                let method = data[offset];
                let alpha = f32::from_le_bytes([
                    data[offset+1], data[offset+2],
                    data[offset+3], data[offset+4],
                ]);
                offset += EMB_SURGERY_BYTES;
                emb_surgery_to_string(method, alpha)
            } else {
                String::new()
            };

            let e8e9 = flags & V4_FLAG_E8E9 != 0;

            // Parse byte-shuffle stride (flag 0x08, R-029)
            let shuffle_stride = if flags & V4_FLAG_SHUFFLE != 0 {
                if data.len() < offset + 1 {
                    return Err(AzError::Format(format!(
                        "RDKT v{} shuffle truncated: {} < {}", version, data.len(), offset + 1
                    )));
                }
                let s = data[offset];
                offset += 1;
                s
            } else {
                0
            };

            // Parse delta stride (flag 0x10, R-030)
            let delta_stride = if flags & V4_FLAG_DELTA != 0 {
                if data.len() < offset + 1 {
                    return Err(AzError::Format(format!(
                        "RDKT v{} delta truncated: {} < {}", version, data.len(), offset + 1
                    )));
                }
                let s = data[offset];
                offset += 1;
                s
            } else {
                0
            };

            // Parse adaptive-skip threshold (flag 0x20, R-033)
            let skip_threshold = if flags & V4_FLAG_ADAPTIVE_SKIP != 0 {
                if data.len() < offset + 1 {
                    return Err(AzError::Format(format!(
                        "RDKT v{} adaptive-skip truncated: {} < {}", version, data.len(), offset + 1
                    )));
                }
                let s = data[offset];
                offset += 1;
                s
            } else {
                0
            };

            // Parse backbone choice (flag 0x40, R-039)
            let backbone = if flags & V4_FLAG_BACKBONE != 0 {
                if data.len() < offset + 1 {
                    return Err(AzError::Format(format!(
                        "RDKT v{} backbone truncated: {} < {}", version, data.len(), offset + 1
                    )));
                }
                let b = data[offset];
                offset += 1;
                BackboneChoice::from_header_byte(b).ok_or_else(|| {
                    AzError::Format(format!("RDKT v{} unknown backbone: {}", version, b))
                })?
            } else {
                BackboneChoice::Rwkv
            };

            let enhanced_cm = flags & V4_FLAG_ENHANCED_CM != 0;
            check_contract_backbone(numeric_contract, backbone)?;

            Ok(HeaderInfo {
                version, total_bytes, token_count: None,
                bias_lr, ngram_scale, mix_eta,
                emb_surgery, e8e9, shuffle_stride, delta_stride,
                skip_threshold, backbone, enhanced_cm, profile, numeric_contract,
                reset_log2, coder,
                header_size: offset,
            })
        }
        _ => Err(AzError::Format(format!(
            "unsupported RDKT version {}", version
        ))),
    }
}

/// Mamba / MambaByte: the only backbones with FMA kernels (numeric contract 2).
fn is_mamba_family(backbone: BackboneChoice) -> bool {
    matches!(backbone, BackboneChoice::Mamba | BackboneChoice::MambaByte)
}

/// Contract 2 (fma-v1) is only defined for the Mamba family (R-107): reject it
/// for any other backbone while parsing, before a model is loaded.
fn check_contract_backbone(contract: NumericContract, backbone: BackboneChoice) -> AzResult<()> {
    if contract.uses_fma() && !is_mamba_family(backbone) {
        return Err(AzError::Format(format!(
            "RDKT numeric contract {} is only defined for the Mamba family, not backbone {}",
            contract.name(), backbone
        )));
    }
    Ok(())
}

/// Numeric contract for `--numeric` (R-107): "" / "auto" / "fmath" -> contract 1
/// (default: unchanged bitstreams), "fma" -> contract 2 (FMA GEMV kernels).
pub fn parse_numeric_flag(s: &str) -> AzResult<NumericContract> {
    match s.to_ascii_lowercase().as_str() {
        "" | "auto" | "fmath" | "fmath-v1" | "1" => Ok(NumericContract::FmathV1),
        "fma" | "fma-v1" | "2" => Ok(NumericContract::FmaV1),
        _ => Err(AzError::Parse { context: "--numeric".into(), value: format!("{} (expected fmath|fma)", s) }),
    }
}

/// `--coder` (R-124): "" / "auto" / "64" -> the 64-bit coder every archive gets by default;
/// "32" -> the pre-R-124 coder (single-file compress only), to reproduce older archives.
pub fn parse_coder_flag(s: &str) -> AzResult<CoderKind> {
    match s.to_ascii_lowercase().as_str() {
        "" | "auto" | "64" => Ok(CoderKind::Range64),
        "32" => Ok(CoderKind::Range32),
        _ => Err(AzError::Parse { context: "--coder".into(), value: format!("{} (expected 64|32)", s) }),
    }
}

/// `--backbone` (R-039): `None` = "" / "auto" (route by content). A name that is not a
/// backbone is an error listing the valid values, never a silent fallback to the default route.
pub fn parse_backbone_flag(s: &str) -> AzResult<Option<BackboneChoice>> {
    BackboneChoice::from_cli(s).map_err(|e| AzError::Parse { context: "--backbone".into(), value: e })
}

/// `--quant` as the RWKV quantization override: `None` = "" / "auto". An unknown level is an
/// error (for RWKV it used to mean "auto" silently). The Mamba family additionally goes
/// through `resolve_compress_profile` / `resolve_decompress_profile`.
pub fn parse_quant_override(s: &str) -> AzResult<Option<QuantPolicy>> {
    model_loader::parse_quant_flag(s).map_err(|e| AzError::Parse { context: "--quant".into(), value: e })
}

/// Validate a preprocessing mode (`--e8e9`, `--shuffle`, `--delta`): "" / "auto", "on", "off"
/// and, when `strides`, "on:N" with N in 0..=255. Any other value used to mean "auto" (or the
/// default stride) silently; now it is an error listing the valid values.
pub fn check_mode_flag(flag: &str, value: &str, strides: bool) -> AzResult<()> {
    let stride_ok = strides && value.strip_prefix("on:").is_some_and(|n| n.parse::<u8>().is_ok());
    if matches!(value, "" | "auto" | "on" | "off") || stride_ok {
        return Ok(());
    }
    let valid = if strides { "auto, on, on:N (N = 0..255), off" } else { "auto, on, off" };
    Err(AzError::Parse { context: flag.into(), value: format!("{} (valid values: {})", value, valid) })
}

/// Header of one archive file, read from its first bytes (None if unreadable).
fn read_header_prefix(p: &std::path::Path) -> Option<HeaderInfo> {
    use std::io::Read;
    let mut buf = Vec::with_capacity(64);
    std::fs::File::open(p).ok()?.take(64).read_to_end(&mut buf).ok()?;
    validate_magic(&buf).ok()?;
    parse_header(&buf).ok()
}

/// Archive file extensions: `.rdkt`, and `.azth` for archives written before the rename.
pub fn has_archive_ext(p: &std::path::Path) -> bool {
    p.extension().map_or(false, |e| e == "rdkt" || e == "azth")
}

/// File name without its archive extension (`.rdkt` or legacy `.azth`).
pub fn strip_archive_ext(name: &str) -> &str {
    name.strip_suffix(".rdkt").or_else(|| name.strip_suffix(".azth")).unwrap_or(name)
}

/// Numeric contract of a `decompress --input-dir` batch (R-107). The process
/// loads one kernel family, so all Mamba-family archives of the batch must agree
/// on FMA vs plain kernels; a mixed batch fails before any model load.
/// Unreadable archives are skipped here (the batch itself reports them).
fn batch_numeric_contract(dir: &str) -> AzResult<NumericContract> {
    let entries = std::fs::read_dir(dir).map_err(|e| AzError::Io { path: dir.to_string(), source: e })?;
    let (mut fma, mut plain) = (0usize, 0usize);
    for p in entries.filter_map(|e| e.ok()).map(|e| e.path()) {
        if !p.is_file() || !has_archive_ext(&p) {
            continue;
        }
        match read_header_prefix(&p) {
            Some(h) if is_mamba_family(h.backbone) && h.numeric_contract.uses_fma() => fma += 1,
            Some(h) if is_mamba_family(h.backbone) => plain += 1,
            _ => {}
        }
    }
    if fma > 0 && plain > 0 {
        return Err(AzError::Format(format!(
            "batch mixes numeric contracts ({} fma-v1 and {} plain-kernel Mamba archives); \
             decompress them from separate directories", fma, plain
        )));
    }
    Ok(if fma > 0 { NumericContract::FmaV1 } else { NumericContract::CURRENT })
}

/// Extract stream and CRC from RDKT payload given header size and version.
pub fn extract_stream_and_crc_v(
    data: &[u8], header_size: usize, version: u8,
) -> AzResult<(&[u8], Option<u32>)> {
    let payload = data.get(header_size..).ok_or_else(|| {
        AzError::Format(format!("truncated RDKT file: {} bytes, header needs {}", data.len(), header_size))
    })?;
    if version < 3 {
        return Ok((payload, None));
    }
    if payload.len() < CRC_SIZE {
        return Err(AzError::Format(format!(
            "truncated RDKT file: payload is {} bytes, CRC-32 needs {}", payload.len(), CRC_SIZE
        )));
    }
    let split = payload.len() - CRC_SIZE;
    let crc_bytes = &payload[split..];
    let stored_crc = u32::from_le_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
    Ok((&payload[..split], Some(stored_crc)))
}

/// Every encoded token covers >= 1 input byte, so a valid v4 stream has at most `total_bytes`
/// tokens. Stops a corrupt stream that keeps decoding zero-length ids from looping forever.
/// Shared by `cmd_decompress` and the API decoder (`api::decompress_bytes`).
pub fn check_token_budget(tokens: usize, written: usize, total_bytes: usize) -> AzResult<()> {
    if tokens >= total_bytes {
        return Err(AzError::Decode {
            token_idx: tokens,
            detail: format!("{} tokens decoded but only {} of {} bytes", tokens, written, total_bytes),
        });
    }
    Ok(())
}

/// Compression needs at least one token; an empty input has nothing to encode.
pub fn reject_empty_input(raw: &[u8]) -> AzResult<()> {
    if raw.is_empty() {
        return Err(AzError::Format("empty input".into()));
    }
    Ok(())
}

/// Build AZTH v4 header bytes.
pub fn build_v4_header(
    total_bytes: u32, bias_lr: f32, ngram_scale: f32, mix_eta: f32,
    emb_surgery: &str, e8e9: bool, shuffle_stride: u8, delta_stride: u8,
    skip_threshold: u8, backbone: BackboneChoice, enhanced_cm: bool,
) -> Vec<u8> {
    let custom_hp = !uses_default_hp(bias_lr, ngram_scale, mix_eta);
    let (emb_method, emb_alpha) = parse_emb_surgery_str(emb_surgery);
    let has_emb = emb_method != EMB_METHOD_NONE;
    let has_shuffle = shuffle_stride > 1;
    let has_delta = delta_stride > 0;
    let has_skip = skip_threshold > 0;
    let has_backbone = backbone != BackboneChoice::Rwkv;

    let mut flags: u8 = 0;
    if custom_hp { flags |= V4_FLAG_CUSTOM_HP; }
    if has_emb { flags |= V4_FLAG_EMB_SURGERY; }
    if e8e9 { flags |= V4_FLAG_E8E9; }
    if has_shuffle { flags |= V4_FLAG_SHUFFLE; }
    if has_delta { flags |= V4_FLAG_DELTA; }
    if has_skip { flags |= V4_FLAG_ADAPTIVE_SKIP; }
    if has_backbone { flags |= V4_FLAG_BACKBONE; }
    if enhanced_cm { flags |= V4_FLAG_ENHANCED_CM; }

    let mut cap = V4_HEADER_BASE;
    if custom_hp { cap += 12; }
    if has_emb { cap += EMB_SURGERY_BYTES; }
    if has_shuffle { cap += 1; }
    if has_delta { cap += 1; }
    if has_skip { cap += 1; }
    if has_backbone { cap += 1; }

    let mut hdr = Vec::with_capacity(cap);
    hdr.extend_from_slice(MAGIC_V4);
    hdr.extend_from_slice(&total_bytes.to_le_bytes());
    hdr.push(flags);
    if custom_hp {
        hdr.extend_from_slice(&bias_lr.to_le_bytes());
        hdr.extend_from_slice(&ngram_scale.to_le_bytes());
        hdr.extend_from_slice(&mix_eta.to_le_bytes());
    }
    if has_emb {
        hdr.push(emb_method);
        hdr.extend_from_slice(&emb_alpha.to_le_bytes());
    }
    if has_shuffle {
        hdr.push(shuffle_stride);
    }
    if has_delta {
        hdr.push(delta_stride);
    }
    if has_skip {
        hdr.push(skip_threshold);
    }
    if has_backbone {
        hdr.push(backbone.header_byte());
    }
    hdr
}

/// Build the RDKT header for a given weight profile (R-099).
/// Always v5 since R-104 F1: v4 layout with version 5 and PROFILE inserted after
/// FLAGS, carrying the quant code and the numeric contract. Mamba-family
/// archives carry `model_loader::process_contract()` (the contract the loaded
/// models' kernels implement, R-107; default fmath-v1); other backbones always
/// `NumericContract::CURRENT`. Pre-R-104 decoders reject it up front
/// (reserved PROFILE bit 4), never with a CRC mismatch.
pub fn build_header(
    total_bytes: u32, bias_lr: f32, ngram_scale: f32, mix_eta: f32,
    emb_surgery: &str, e8e9: bool, shuffle_stride: u8, delta_stride: u8,
    skip_threshold: u8, backbone: BackboneChoice, enhanced_cm: bool,
    profile: WeightProfile, reset_log2: u8,
) -> Vec<u8> {
    let contract = if is_mamba_family(backbone) { model_loader::process_contract() } else { NumericContract::CURRENT };
    let mut hdr = build_v4_header(
        total_bytes, bias_lr, ngram_scale, mix_eta, emb_surgery, e8e9,
        shuffle_stride, delta_stride, skip_threshold, backbone, enhanced_cm,
    );
    set_v5_profile(&mut hdr, profile, contract, reset_log2);
    hdr
}

/// Turn a v4 header into v5 with PROFILE = `profile` | `contract` << 4 [| RESET flag] |
/// WIDE_CODER (R-124, always: the encoder writes `CoderKind::CURRENT`), followed by
/// RESET_LOG2 when `reset_log2 > 0` (R-108).
fn set_v5_profile(hdr: &mut Vec<u8>, profile: WeightProfile, contract: NumericContract, reset_log2: u8) {
    hdr[..8].copy_from_slice(MAGIC_V5);
    let mut p = profile_byte(profile, contract) | V5_PROFILE_WIDE_CODER;
    if reset_log2 > 0 {
        p |= V5_PROFILE_RESET_FLAG;
        hdr.insert(V4_HEADER_BASE, reset_log2);
    }
    hdr.insert(V4_HEADER_BASE, p);
}

/// R-124: make a v5 header declare `coder` (the builders declare `CoderKind::CURRENT`).
pub fn declare_coder(hdr: &mut [u8], coder: CoderKind) {
    match coder {
        CoderKind::Range64 => hdr[V4_HEADER_BASE] |= V5_PROFILE_WIDE_CODER,
        CoderKind::Range32 => hdr[V4_HEADER_BASE] &= !V5_PROFILE_WIDE_CODER,
    }
}

/// `build_header` with an explicit numeric contract (R-107), e.g. the one the
/// loaded model's kernels implement (`DynModel::write_contract`).
pub fn build_header_with(
    total_bytes: u32, bias_lr: f32, ngram_scale: f32, mix_eta: f32,
    emb_surgery: &str, e8e9: bool, shuffle_stride: u8, delta_stride: u8,
    skip_threshold: u8, backbone: BackboneChoice, enhanced_cm: bool,
    profile: WeightProfile, contract: NumericContract, reset_log2: u8,
) -> AzResult<Vec<u8>> {
    check_contract_backbone(contract, backbone)?;
    let mut hdr = build_v4_header(
        total_bytes, bias_lr, ngram_scale, mix_eta, emb_surgery, e8e9,
        shuffle_stride, delta_stride, skip_threshold, backbone, enhanced_cm,
    );
    set_v5_profile(&mut hdr, profile, contract, reset_log2);
    Ok(hdr)
}

/// R-108: resolve the reset period for compression from `--reset-every` (empty = backbone default).
/// Non-Mamba backbones never reset; an explicit non-zero value for them is reported and ignored.
pub fn resolve_reset_log2(reset_every: &str, backbone: BackboneChoice) -> AzResult<u8> {
    if reset_every.is_empty() {
        return Ok(default_reset_log2(backbone));
    }
    let log2 = parse_reset_every(reset_every)?;
    if log2 > 0 && !resets_with_length(backbone) {
        eprintln!("[compress] WARNING: --reset-every applies to the Mamba family only; {} never resets", backbone);
        return Ok(0);
    }
    Ok(log2)
}

/// Resolve the Mamba weight profile for compression from `--quant` (R-099).
/// "auto"/unspecified -> `model_loader::AUTO_MAMBA_PROFILE` (Q8 since R-098: 3.3x faster,
/// <+1.3% BPB). Deterministic: no timing-based selection, the profile is in the header.
/// Non-Mamba backbones always report F32 (their quant is not in the profile).
pub fn resolve_compress_profile(quant: &str, backbone: BackboneChoice) -> AzResult<WeightProfile> {
    if !matches!(backbone, BackboneChoice::Mamba | BackboneChoice::MambaByte) {
        return Ok(WeightProfile::F32);
    }
    let requested = WeightProfile::from_cli(quant)
        .map_err(|e| AzError::Parse { context: "--quant".into(), value: e })?;
    Ok(requested.unwrap_or(model_loader::AUTO_MAMBA_PROFILE))
}

/// Resolve the profile for decompression: the header is authoritative.
/// An explicit, conflicting `--quant` is rejected before any decoding (R-099).
pub fn resolve_decompress_profile(quant: &str, hdr: &HeaderInfo) -> AzResult<WeightProfile> {
    let mamba = matches!(hdr.backbone, BackboneChoice::Mamba | BackboneChoice::MambaByte);
    if !mamba {
        if hdr.profile != WeightProfile::F32 {
            return Err(AzError::Format(format!(
                "RDKT v{} declares weight profile {} for backbone {} (only Mamba supports profiles)",
                hdr.version, hdr.profile, hdr.backbone
            )));
        }
        return Ok(WeightProfile::F32);
    }
    let requested = WeightProfile::from_cli(quant)
        .map_err(|e| AzError::Parse { context: "--quant".into(), value: e })?;
    match requested {
        Some(p) if p != hdr.profile => Err(AzError::Format(format!(
            "weight profile mismatch: archive was compressed with Mamba profile {} but --quant {} \
             was requested; decompression needs the identical profile (omit --quant to use the header)",
            hdr.profile, quant
        ))),
        _ => Ok(hdr.profile),
    }
}

/// Parse header hyperparameters with NaN/Inf validation.
pub fn parse_hyperparams(data: &[u8]) -> AzResult<(f32, f32, f32)> {
    let bias_lr = f32::from_le_bytes([data[16], data[17], data[18], data[19]]);
    let ngram_scale = f32::from_le_bytes([data[20], data[21], data[22], data[23]]);
    let mix_eta = f32::from_le_bytes([data[24], data[25], data[26], data[27]]);
    for (name, val) in [("bias_lr", bias_lr), ("ngram_scale", ngram_scale), ("mix_eta", mix_eta)] {
        if !val.is_finite() {
            return Err(AzError::Format(format!(
                "invalid hyperparameter {}={} (NaN or Inf)", name, val
            )));
        }
    }
    Ok((bias_lr, ngram_scale, mix_eta))
}

/// Extract stream and CRC from v2/v3 RDKT (fixed HEADER_SIZE offset).
/// Kept for backward-compat tests. Production code uses extract_stream_and_crc_v.
#[cfg(test)]
fn extract_stream_and_crc(data: &[u8], version: u8) -> (&[u8], Option<u32>) {
    let payload = &data[HEADER_SIZE..];
    if version >= 3 && payload.len() >= CRC_SIZE {
        let split = payload.len() - CRC_SIZE;
        let stream = &payload[..split];
        let crc_bytes = &payload[split..];
        let stored_crc = u32::from_le_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
        (stream, Some(stored_crc))
    } else {
        (payload, None)
    }
}

/// Build CDF from logits for current prediction step, under the numeric contract and for
/// the coder this build writes (`NumericContract::CURRENT`, `CoderKind::CURRENT`).
pub fn cdf_from_logits(logits: &[f32]) -> Cdf {
    cdf_from_logits_with(logits, NumericContract::CURRENT, CoderKind::CURRENT)
}

/// Build CDF from logits under an explicit numeric contract (R-104).
/// Uses f64 softmax to preserve tail precision for 65K vocab. The `exp` is the
/// only transcendental here: fmath-v1 (portable) or, for legacy archives, std
/// libm. A decoder must pass the contract and the coder taken from the archive header
/// (the coder fixes the CDF total, R-124).
pub fn cdf_from_logits_with(logits: &[f32], contract: NumericContract, coder: CoderKind) -> Cdf {
    cdf_from_logits_total(logits, contract, coder.cdf_total())
}

/// `cdf_from_logits_with` for an explicit CDF total (the format only uses `CoderKind::cdf_total`;
/// `cm-ablate` sweeps other totals).
pub fn cdf_from_logits_total(logits: &[f32], contract: NumericContract, total: u32) -> Cdf {
    thread_local! {
        /// Exponentials of one prediction step; reused by every call on the thread (R-118).
        static EXPS: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
    }
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
    let mut exps = EXPS.with(|c| c.take());
    exps.resize(logits.len(), 0.0);
    contract.exp_shifted_into(logits, max_l, &mut exps);
    // The sum keeps the element order: it is part of the coded stream.
    let mut sum = 0.0f64;
    for &e in exps.iter() {
        sum += e;
    }
    let cdf = Cdf::from_exps_total(&exps, sum, total);
    EXPS.with(|c| c.set(exps));
    cdf
}

/// Decode a symbol with bounds checking, returning AzResult.
fn decode_checked(
    dec: &mut StreamDecoder, cdf: &Cdf, vocab_size: usize, token_idx: usize,
) -> AzResult<u32> {
    dec.decode_symbol_checked(cdf, vocab_size)
        .map(|sym| sym as u32)
        .map_err(|e| AzError::Decode { token_idx, detail: e.to_string() })
}

/// Coder efficiency metrics: theoretical vs actual compression.
pub struct CoderMetrics {
    pub input_bytes: usize,
    pub compressed_bytes: usize,
    pub ce_bits: f64,
}

impl CoderMetrics {
    /// Bits per byte of the compressed output.
    pub fn compressed_bpb(&self) -> f64 {
        self.compressed_bytes as f64 * 8.0 / self.input_bytes.max(1) as f64
    }

    /// Theoretical bits per byte (cross-entropy).
    pub fn ce_bpb(&self) -> f64 {
        self.ce_bits / self.input_bytes.max(1) as f64
    }

    /// Overhead in BPB: how many extra bits the coder adds beyond entropy.
    pub fn overhead_bpb(&self) -> f64 {
        self.compressed_bpb() - self.ce_bpb()
    }

    /// Coding efficiency as percentage (100% = perfect, entropy-optimal).
    /// Returns ce_bits / actual_bits * 100.
    pub fn efficiency_pct(&self) -> f64 {
        let actual_bits = self.compressed_bytes as f64 * 8.0;
        if actual_bits <= 0.0 { return 0.0; }
        (self.ce_bits / actual_bits) * 100.0
    }

    /// Compression ratio: compressed / original.
    pub fn ratio(&self) -> f64 {
        self.compressed_bytes as f64 / self.input_bytes.max(1) as f64
    }
}

/// Result of content detection + preprocessing (R-027..R-031).
pub struct Prepared<'a> {
    /// Bytes that enter the tokenizer/coder (borrowed when no transform applied).
    pub data: Cow<'a, [u8]>,
    pub content_type: crate::domain::content_detect::ContentType,
    pub e8e9: bool,
    pub shuffle: u8,
    pub delta: u8,
}

/// Content-type detection and E8E9 / byte-shuffle / delta preprocessing with the
/// CLI modes of `compress` ("auto" = empty). Shared by single-file compress and
/// the lockstep batch (R-100) so both take identical decisions; `tag` prefixes
/// the log lines.
pub fn preprocess_input<'a>(
    input: &'a [u8], e8e9_mode: &str, shuffle_mode: &str, delta_mode: &str, tag: &str,
) -> Prepared<'a> {
    // Content-type detection (R-028): classify input for preprocessing dispatch
    let (content_type, content_features) =
        crate::domain::content_detect::detect_content_type(input);
    eprintln!("[{}] content: {} ({})", tag, content_type, content_features);

    // E8E9 preprocessing (R-027): detect and transform x86 executables
    let (e8e9_applied, e8e9_data) = match e8e9_mode {
        "on" => {
            let (transformed, stats) =
                crate::domain::preprocess::e8e9_encode_with_stats(input);
            eprintln!("[{}] E8E9: forced ON — {} E8 + {} E9, {} transformed, {} skipped", tag,
                      stats.e8_count, stats.e9_count, stats.transformed, stats.skipped);
            (true, Some(transformed))
        }
        "off" => {
            eprintln!("[{}] E8E9: disabled", tag);
            (false, None)
        }
        _ => {
            // auto-detect (default)
            if crate::domain::preprocess::detect_e8e9(input) {
                let (transformed, stats) =
                    crate::domain::preprocess::e8e9_encode_with_stats(input);
                eprintln!("[{}] E8E9: auto-detected — {} E8 + {} E9, {} transformed", tag,
                          stats.e8_count, stats.e9_count, stats.transformed);
                (true, Some(transformed))
            } else {
                (false, None)
            }
        }
    };
    let post_e8e9: &[u8] = e8e9_data.as_deref().unwrap_or(input);

    // Byte-plane shuffle (R-029): cluster float exponent bytes
    let (shuffle_applied, shuffle_data) = match shuffle_mode {
        "off" => {
            eprintln!("[{}] shuffle: disabled", tag);
            (0u8, None)
        }
        s if s.starts_with("on:") => {
            let stride: u8 = s[3..].parse().unwrap_or(4);
            let shuffled = crate::domain::byte_shuffle::byte_shuffle(post_e8e9, stride as usize);
            eprintln!("[{}] shuffle: forced ON stride={}", tag, stride);
            (stride, Some(shuffled))
        }
        "on" => {
            let shuffled = crate::domain::byte_shuffle::byte_shuffle(post_e8e9, 4);
            eprintln!("[{}] shuffle: forced ON stride=4", tag);
            (4, Some(shuffled))
        }
        _ => {
            use crate::domain::content_detect::ContentType;
            if content_type == ContentType::FloatArray {
                // FloatArray: stride=4 for float32 byte-plane grouping
                let shuffled = crate::domain::byte_shuffle::byte_shuffle(post_e8e9, 4);
                eprintln!("[{}] shuffle: auto-applied stride=4 (float-array detected)", tag);
                (4, Some(shuffled))
            } else if content_type == ContentType::GenericBinary {
                // GenericBinary: try record-length detection (R-031)
                if let Some(r) = crate::domain::record_detect::detect_records(post_e8e9) {
                    let shuffled = crate::domain::byte_shuffle::byte_shuffle(post_e8e9, r);
                    eprintln!("[{}] shuffle: auto-applied stride={} (records detected)", tag, r);
                    (r as u8, Some(shuffled))
                } else {
                    (0, None)
                }
            } else {
                (0, None)
            }
        }
    };
    let post_shuffle: &[u8] = shuffle_data.as_deref().unwrap_or(post_e8e9);

    // Delta coding (R-030): byte-level differences after shuffle
    let (delta_applied, delta_data) = match delta_mode {
        "off" => {
            eprintln!("[{}] delta: disabled", tag);
            (0u8, None)
        }
        s if s.starts_with("on:") => {
            let stride: u8 = s[3..].parse().unwrap_or(1);
            let encoded = crate::domain::delta::delta_encode(post_shuffle, stride as usize);
            eprintln!("[{}] delta: forced ON stride={}", tag, stride);
            (stride, Some(encoded))
        }
        "on" => {
            let encoded = crate::domain::delta::delta_encode(post_shuffle, 1);
            eprintln!("[{}] delta: forced ON stride=1", tag);
            (1, Some(encoded))
        }
        _ => {
            // auto: apply only for FloatArray pipeline (shuffle stride=4)
            use crate::domain::content_detect::ContentType;
            if shuffle_applied > 0 && content_type == ContentType::FloatArray {
                let encoded = crate::domain::delta::delta_encode(post_shuffle, 1);
                eprintln!("[{}] delta: auto-applied stride=1 (float-array pipeline)", tag);
                (1, Some(encoded))
            } else {
                (0, None)
            }
        }
    };
    let data: Cow<'a, [u8]> = match delta_data.or(shuffle_data).or(e8e9_data) {
        Some(v) => Cow::Owned(v),
        None => Cow::Borrowed(input),
    };
    Prepared { data, content_type, e8e9: e8e9_applied, shuffle: shuffle_applied, delta: delta_applied }
}

pub fn cmd_compress(args: &[String]) -> AzResult<()> {
    let mut input_path = "data/enwik8".to_string();
    let mut output_path = String::new();
    let mut input_dir = String::new();
    let mut output_dir = String::new();
    let mut jobs: usize = crate::application::lockstep::DEFAULT_SLOTS;
    let mut weights_dir = "weights/rwkv7-0.1b".to_string();
    let mut max_bytes: usize = 0;
    let mut bias_lr: f32 = 0.30;
    let mut ngram_scale: f32 = 0.5;
    let mut mix_eta: f32 = 0.01;
    let mut quant_str = String::new();
    let mut emb_surgery = String::new();
    let mut no_governor = false;
    let mut e8e9_mode = String::new();
    let mut shuffle_mode = String::new();
    let mut delta_mode = String::new();
    let mut verbose = false;
    let mut adaptive_skip: u8 = 0; // 0=off, 1-99=threshold%
    let mut gpu_requested = false;
    let mut tokenizer_mode = String::new();
    let mut model_size = String::new();
    let mut backbone_str = String::new();
    let mut numeric_str = String::new();
    let mut reset_every_str = String::new();
    let mut coder_str = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = next_arg(args, &mut i, "--input")?.to_string(); }
            "--output" => { output_path = next_arg(args, &mut i, "--output")?.to_string(); }
            "--input-dir" => { input_dir = next_arg(args, &mut i, "--input-dir")?.to_string(); }
            "--output-dir" => { output_dir = next_arg(args, &mut i, "--output-dir")?.to_string(); }
            "--jobs" => { jobs = parse_arg(next_arg(args, &mut i, "--jobs")?, "--jobs")?; }
            "--weights" => { weights_dir = next_arg(args, &mut i, "--weights")?.to_string(); }
            "--reset-every" => { reset_every_str = next_arg(args, &mut i, "--reset-every")?.to_string(); }
            "--bytes" => { max_bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?; }
            "--lr" => { bias_lr = parse_arg(next_arg(args, &mut i, "--lr")?, "--lr")?; }
            "--ngram-scale" => { ngram_scale = parse_arg(next_arg(args, &mut i, "--ngram-scale")?, "--ngram-scale")?; }
            "--mix-eta" => { mix_eta = parse_arg(next_arg(args, &mut i, "--mix-eta")?, "--mix-eta")?; }
            "--quant" => { quant_str = next_arg(args, &mut i, "--quant")?.to_string(); }
            "--emb-surgery" => { emb_surgery = next_arg(args, &mut i, "--emb-surgery")?.to_string(); }
            "--no-governor" => { no_governor = true; }
            "--e8e9" => { e8e9_mode = next_arg(args, &mut i, "--e8e9")?.to_string(); }
            "--shuffle" => { shuffle_mode = next_arg(args, &mut i, "--shuffle")?.to_string(); }
            "--delta" => { delta_mode = next_arg(args, &mut i, "--delta")?.to_string(); }
            "--verbose" | "-v" => { verbose = true; }
            "--adaptive-skip" => { adaptive_skip = 95; }
            "--skip-threshold" => {
                let val: u8 = parse_arg(next_arg(args, &mut i, "--skip-threshold")?, "--skip-threshold")?;
                adaptive_skip = val.max(1);
            }
            "--gpu" => { gpu_requested = true; }
            "--tokenizer" => { tokenizer_mode = next_arg(args, &mut i, "--tokenizer")?.to_string(); }
            "--model-size" => { model_size = next_arg(args, &mut i, "--model-size")?.to_string(); }
            "--backbone" => { backbone_str = next_arg(args, &mut i, "--backbone")?.to_string(); }
            "--numeric" => { numeric_str = next_arg(args, &mut i, "--numeric")?.to_string(); }
            "--coder" => { coder_str = next_arg(args, &mut i, "--coder")?.to_string(); }
            _ => {}
        }
        i += 1;
    }

    // Flags with enumerated values: a misspelled value is an error before any work,
    // never a silent default (`--backbone rwkvv` used to compress with Mamba).
    let coder = parse_coder_flag(&coder_str)?;
    let backbone_cli = parse_backbone_flag(&backbone_str)?;
    let quant_override = parse_quant_override(&quant_str)?;
    check_mode_flag("--e8e9", &e8e9_mode, false)?;
    check_mode_flag("--shuffle", &shuffle_mode, true)?;
    check_mode_flag("--delta", &delta_mode, true)?;

    // Numeric contract (R-107): fixed for the whole process before any model load;
    // Mamba-family models get its kernels and every Mamba archive records it.
    let numeric = parse_numeric_flag(&numeric_str)?;
    model_loader::set_process_contract(numeric);

    // Infrastructure gates: GPU, BPE tokenizer, model-size (R-033 framework)
    if gpu_requested {
        return Err(AzError::Format(
            "GPU acceleration not available (requires CUDA runtime and discrete GPU)".into()
        ));
    }
    if tokenizer_mode == "bpe" {
        return Err(AzError::Format(
            "BPE tokenizer not available (requires trained vocabulary at weights/bpe-vocab.json)".into()
        ));
    }
    if model_size == "tiny" {
        return Err(AzError::Format(
            "Tiny model not available (requires distilled weights at weights/rwkv7-tiny/)".into()
        ));
    }

    // Hardware governor (R-HW1)
    let governor = crate::infrastructure::governor::HardwareGovernor::new(!no_governor);
    governor.preflight().map_err(|e| AzError::Format(format!("governor: {}", e)))?;
    governor.start_watchdog();

    // Batch mode: --input-dir + --output-dir
    if !input_dir.is_empty() {
        if output_dir.is_empty() {
            return Err(AzError::Parse {
                context: "--output-dir".into(), value: "(required with --input-dir)".into(),
            });
        }
        if adaptive_skip > 0 {
            return Err(AzError::Format(
                "--adaptive-skip is not supported in batch mode (single-file compress only)".into(),
            ));
        }
        if coder != CoderKind::CURRENT {
            return Err(AzError::Format(
                "--coder 32 is not supported in batch mode (single-file compress only)".into(),
            ));
        }
        let opts = crate::application::lockstep::BatchOptions {
            slots: jobs, weights_dir, quant: quant_str, emb_surgery, max_bytes,
            bias_lr, ngram_scale, mix_eta, e8e9_mode, shuffle_mode, delta_mode, backbone: backbone_str,
            reset_every: reset_every_str,
        };
        return crate::application::lockstep::compress_dir(&input_dir, &output_dir, &opts, Some(&governor));
    }

    if output_path.is_empty() {
        return Err(AzError::Parse {
            context: "--output".to_string(), value: "(missing)".to_string(),
        });
    }

    let mut timer = PhaseTimer::new();

    timer.start("read");
    let raw_bytes = crate::domain::error::read_file(&input_path)?;
    reject_empty_input(&raw_bytes)?;
    let total_bytes = if max_bytes > 0 { max_bytes.min(raw_bytes.len()) } else { raw_bytes.len() };
    let input_slice = &raw_bytes[..total_bytes];
    eprintln!("[compress] input: {} ({} bytes)", input_path, total_bytes);

    // Content detection + E8E9/shuffle/delta preprocessing (R-027..R-031)
    let prep = preprocess_input(input_slice, &e8e9_mode, &shuffle_mode, &delta_mode, "compress");
    let content_type = prep.content_type;
    let (e8e9_applied, shuffle_applied, delta_applied) = (prep.e8e9, prep.shuffle, prep.delta);
    let compress_slice: &[u8] = &prep.data;

    // Backbone routing (R-039): explicit `--backbone`, else by content type.
    let backbone_choice = backbone_cli
        .unwrap_or_else(|| crate::domain::backbone::route_backbone(&content_type));
    eprintln!("[compress] backbone: {} ({})",
        backbone_choice, if backbone_cli.is_none() { "auto" } else { "manual" });

    // Weight profile (R-099): recorded in the header (v5) when != F32.
    let mamba_profile = resolve_compress_profile(&quant_str, backbone_choice)?;
    if is_mamba_family(backbone_choice) {
        eprintln!("[compress] weight profile: {}", mamba_profile);
    } else if numeric.uses_fma() {
        eprintln!("[compress] WARNING: --numeric fma applies to the Mamba family only; {} uses fmath-v1",
            backbone_choice);
    }

    timer.start("model_load");
    let (mut model, tokenizer) = model_loader::load_dyn_model(
        backbone_choice, &weights_dir, quant_override, mamba_profile,
    );
    let v = model.vocab_size();
    let contract = model.write_contract();
    eprintln!("[compress] numeric contract: {} ({})", contract.header_code(), contract.name());

    if !emb_surgery.is_empty() {
        model.embedding_surgery(&emb_surgery);
    }

    timer.start("tokenize");
    let tokens = tokenizer.encode(compress_slice);
    eprintln!("[compress] tokenized: {} tokens ({:.2} bytes/token)",
              tokens.len(), total_bytes as f64 / tokens.len() as f64);

    timer.start("encode");
    let mut cm = CmEnsemble::new(v, ngram_scale, bias_lr, mix_eta, true);
    let mut enc = StreamEncoder::new(coder);

    // R-108: backbone state reset period (header field; Mamba family default 4096).
    let reset_log2 = resolve_reset_log2(&reset_every_str, backbone_choice)?;
    let mut state = model.create_state();
    state.set_reset_every(reset_every_from_log2(reset_log2));
    let mut scratch = model.create_scratch();
    let mut logits = vec![0.0f32; v];
    let mut ce_bits = 0.0f64;

    let mut ensemble_buf = vec![0.0f32; v];
    let mut probs_buf = vec![0.0f32; v];

    let entropy_thr_f = adaptive_skip as f32 * 0.1;
    let mut skip_count: usize = 0;
    let mut consec_skips: usize = 0;
    let mut entropy_min = f64::INFINITY;
    let mut entropy_max = f64::NEG_INFINITY;
    let mut entropy_sum = 0.0f64;
    const MAX_CONSEC_SKIP: usize = 3;
    if adaptive_skip > 0 {
        eprintln!(
            "[compress] entropy-gate: enabled (thr={:.1} bits)",
            entropy_thr_f
        );
    }

    eprintln!("[compress] encoding ...");
    let t_start = std::time::Instant::now();

    let use_pipeline = model.supports_pipeline() && adaptive_skip == 0;
    // R-098: with the persistent GEMV pool every large GEMV already uses all
    // cores, so head(t-1) and layers(t) run back-to-back on this thread.
    // Same functions, same inputs -> bit-identical logits either way.
    let overlap_head = crate::domain::gemv::pool_threads() <= 1;

    if use_pipeline {
        // R-060: split-head pipeline — overlap LM head(t-1) with layers(t).
        // head(t-1) only reads hidden_a + model weights (immutable).
        // layers(t) reads/writes state + scratch (disjoint).
        let d_hidden = model.hidden_dim();
        let mut hidden_a = vec![0.0f32; d_hidden]; // hidden from step t-1
        let mut hidden_b = vec![0.0f32; d_hidden]; // hidden from step t (work buf)

        // Prime: step 0 — encode uniform, run layers, store hidden[0]
        {
            let tok = tokens[0] as usize;
            let cdf = Cdf::uniform(v);
            enc.encode_symbol(tok, &cdf);
            ce_bits += -(1.0f64 / v as f64).log2();
            cm.observe(tok as u32);
            model.forward_layers_normed(tok, &mut state, &mut scratch, &mut hidden_a);
        }

        // Pipeline steps 1..N
        for t in 1..tokens.len() {
            let tok = tokens[t] as usize;

            if overlap_head {
                // Overlap: worker runs head(hidden_a) → logits; main runs layers(tok) → hidden_b
                std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        model.compute_head_into(&hidden_a, &mut logits);
                    });
                    model.forward_layers_normed(tok, &mut state, &mut scratch, &mut hidden_b);
                    h.join().unwrap();
                });
            } else {
                model.compute_head_into(&hidden_a, &mut logits);
                model.forward_layers_normed(tok, &mut state, &mut scratch, &mut hidden_b);
            }
            // logits = logits[t-1], hidden_b = hidden[t]

            cm.compute_biases(None);
            cm.combine_into(&mut ensemble_buf, &logits);
            let cdf = cdf_from_logits_with(&ensemble_buf, NumericContract::CURRENT, coder);
            enc.encode_symbol(tok, &cdf);
            softmax_into(&ensemble_buf, &mut probs_buf);
            let prob = probs_buf[tok] as f64;
            ce_bits += -prob.max(1e-30).log2();
            cm.update(&probs_buf, tok);
            cm.observe(tok as u32);

            std::mem::swap(&mut hidden_a, &mut hidden_b);

            if t % 100 == 0 {
                governor.apply().map_err(|e| AzError::Format(e))?;
            }
            if t % 1000 == 0 || t == tokens.len() - 1 {
                let elapsed = t_start.elapsed().as_secs_f64();
                let pct = 100.0 * t as f64 / tokens.len() as f64;
                let enc_size = enc.size();
                eprint!(
                    "\r[compress] {:.1}% | {} tokens | ~{} bytes | {:.1} tok/s   ",
                    pct, t, enc_size, t as f64 / elapsed,
                );
            }
        }
    } else {
        // Original path: RWKV or entropy-gate enabled (R-077).
        for t in 0..tokens.len() {
            let tok = tokens[t] as usize;
            let mut gated = false;

            if t == 0 {
                let cdf = Cdf::uniform(v);
                enc.encode_symbol(tok, &cdf);
                let prob = 1.0 / v as f64;
                ce_bits += -prob.log2();
            } else {
                cm.compute_biases(None);

                // R-077: entropy gate — CM-only entropy decides skip.
                // cm_only_entropy writes CM-only logits into ensemble_buf.
                let cm_h = cm.cm_only_entropy(&mut ensemble_buf);
                if adaptive_skip > 0 {
                    let h64 = cm_h as f64;
                    if h64 < entropy_min { entropy_min = h64; }
                    if h64 > entropy_max { entropy_max = h64; }
                    entropy_sum += h64;
                }
                let do_gate = adaptive_skip > 0
                    && consec_skips < MAX_CONSEC_SKIP
                    && cm_h < entropy_thr_f;

                if do_gate {
                    // CM-only logits already in ensemble_buf
                    gated = true;
                } else {
                    // Full path: overwrite ensemble_buf with backbone+CM
                    cm.combine_into(&mut ensemble_buf, &logits);
                }
                let cdf = cdf_from_logits_with(&ensemble_buf, NumericContract::CURRENT, coder);
                enc.encode_symbol(tok, &cdf);
                softmax_into(&ensemble_buf, &mut probs_buf);
                let prob = probs_buf[tok] as f64;
                ce_bits += -prob.max(1e-30).log2();
                cm.update(&probs_buf, tok);
            }

            cm.observe(tok as u32);

            if gated {
                skip_count += 1;
                consec_skips += 1;
            } else {
                model.forward_into(
                    tok, &mut state, &mut scratch, &mut logits,
                );
                consec_skips = 0;
            }

            if t > 0 && t % 100 == 0 {
                governor.apply().map_err(|e| AzError::Format(e))?;
            }
            if t > 0 && (t % 1000 == 0 || t == tokens.len() - 1) {
                let elapsed = t_start.elapsed().as_secs_f64();
                let pct = 100.0 * t as f64 / tokens.len() as f64;
                let enc_size = enc.size();
                eprint!(
                    "\r[compress] {:.1}% | {} tokens | ~{} bytes | {:.1} tok/s   ",
                    pct, t, enc_size, t as f64 / elapsed,
                );
            }
        }
    }

    if adaptive_skip > 0 {
        let skip_pct = 100.0 * skip_count as f64 / tokens.len().max(1) as f64;
        eprintln!(
            "\n[compress] entropy-gate skipped {} / {} forward passes ({:.1}%)",
            skip_count, tokens.len(), skip_pct
        );
        eprintln!(
            "[compress] CM entropy: min={:.2} max={:.2} mean={:.2} bits (thr={:.1})",
            entropy_min, entropy_max,
            entropy_sum / (tokens.len().max(1) - 1) as f64,
            entropy_thr_f
        );
    }

    // R-059: report activation sparsity
    if let Some((total, near_zero)) = model_loader::DynModel::mamba_sparsity(&scratch) {
        if total > 0 {
            let pct = 100.0 * near_zero as f64 / total as f64;
            eprintln!("[compress] gated sparsity: {}/{} channels near-zero ({:.1}%)",
                      near_zero, total, pct);
        }
    }

    let compressed = enc.finish();
    eprintln!();

    if verbose {
        if let Some((layers_us, head_us, tmix_us, cmix_us)) =
            model_loader::DynModel::rwkv_perf(&scratch)
        {
            let layers_ms = layers_us as f64 / 1000.0;
            let head_ms = head_us as f64 / 1000.0;
            let tmix_ms = tmix_us as f64 / 1000.0;
            let cmix_ms = cmix_us as f64 / 1000.0;
            let total_fwd = layers_ms + head_ms;
            let layers_pct = if total_fwd > 0.0 { 100.0 * layers_ms / total_fwd } else { 0.0 };
            let head_pct = if total_fwd > 0.0 { 100.0 * head_ms / total_fwd } else { 0.0 };
            let tmix_pct = if total_fwd > 0.0 { 100.0 * tmix_ms / total_fwd } else { 0.0 };
            let cmix_pct = if total_fwd > 0.0 { 100.0 * cmix_ms / total_fwd } else { 0.0 };
            let ntok = tokens.len().max(1) as f64;
            eprintln!("[compress] forward_pass breakdown (RWKV):");
            eprintln!("  TimeMix  (12 layers):  {:.1}ms ({:.1}%)", tmix_ms, tmix_pct);
            eprintln!("  ChannelMix (12 layers): {:.1}ms ({:.1}%)", cmix_ms, cmix_pct);
            eprintln!("  layers total:           {:.1}ms ({:.1}%)", layers_ms, layers_pct);
            eprintln!("  head (65536x768):       {:.1}ms ({:.1}%)", head_ms, head_pct);
            eprintln!("  total forward:          {:.1}ms", total_fwd);
            eprintln!("  per-token: tmix {:.3}ms, cmix {:.3}ms, head {:.3}ms",
                      tmix_ms / ntok, cmix_ms / ntok, head_ms / ntok);
        }
    }

    timer.start("write");
    // CRC covers the bytes that enter the coder (post-E8E9 if applied).
    // Decompress verifies CRC on decoded bytes, then applies inverse E8E9.
    let input_crc = crc32::crc32(compress_slice);
    let total_u32 = validate_u32_size(total_bytes, "TOTAL_BYTES")?;

    let mut hdr = build_header_with(
        total_u32, bias_lr, ngram_scale, mix_eta, &emb_surgery,
        e8e9_applied, shuffle_applied, delta_applied, adaptive_skip,
        backbone_choice, true, mamba_profile, contract, reset_log2,
    )?;
    declare_coder(&mut hdr, coder);
    let mut output = Vec::with_capacity(hdr.len() + compressed.len() + CRC_SIZE);
    output.extend_from_slice(&hdr);
    output.extend_from_slice(&compressed);
    output.extend_from_slice(&input_crc.to_le_bytes());

    crate::domain::error::write_file(&output_path, &output)?;
    timer.stop();

    let total_time = timer.total_secs();
    let metrics = CoderMetrics {
        input_bytes: total_bytes,
        compressed_bytes: output.len(),
        ce_bits,
    };

    eprintln!();
    eprintln!("[compress] results:");
    eprintln!("  input:          {} bytes", total_bytes);
    eprintln!("  compressed:     {} bytes (ratio: {:.4})", output.len(), metrics.ratio());
    eprintln!("  compressed BPB: {:.4}", metrics.compressed_bpb());
    eprintln!("  cross-ent BPB:  {:.4}", metrics.ce_bpb());
    eprintln!("  coder overhead: {:.4} BPB", metrics.overhead_bpb());
    eprintln!("  coder efficiency: {:.2}%", metrics.efficiency_pct());
    eprintln!("  CRC-32:         {:08X}", input_crc);
    eprintln!("  format:         RDKT v{} (profile {}, numeric contract {})", hdr[4], mamba_profile, contract.name());
    eprintln!("  time:           {:.1}s ({:.1} tok/s)", total_time, tokens.len() as f64 / total_time);
    eprintln!("  output:         {}", output_path);

    if verbose {
        timer.report("compress");
        eprintln!("[compress] coder_metrics_json: {{\"ce_bpb\":{:.6},\"compressed_bpb\":{:.6},\
            \"overhead_bpb\":{:.6},\"efficiency_pct\":{:.2},\"ce_bits\":{:.1},\"actual_bits\":{}}}",
            metrics.ce_bpb(), metrics.compressed_bpb(), metrics.overhead_bpb(),
            metrics.efficiency_pct(), ce_bits, output.len() * 8);
        eprintln!("[compress] timing_json: {}", timer.to_json());
    }
    Ok(())
}

pub fn cmd_decompress(args: &[String]) -> AzResult<()> {
    let mut input_path = String::new();
    let mut output_path = String::new();
    let mut input_dir = String::new();
    let mut output_dir = String::new();
    let mut jobs: usize = crate::application::lockstep::DEFAULT_SLOTS;
    let mut weights_dir = "weights/rwkv7-0.1b".to_string();
    let mut quant_str = String::new();
    let mut emb_surgery = String::new();
    let mut streaming = false;
    let mut no_governor = false;
    let mut verbose = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = next_arg(args, &mut i, "--input")?.to_string(); }
            "--output" => { output_path = next_arg(args, &mut i, "--output")?.to_string(); }
            "--input-dir" => { input_dir = next_arg(args, &mut i, "--input-dir")?.to_string(); }
            "--output-dir" => { output_dir = next_arg(args, &mut i, "--output-dir")?.to_string(); }
            "--jobs" => { jobs = parse_arg(next_arg(args, &mut i, "--jobs")?, "--jobs")?; }
            "--weights" => { weights_dir = next_arg(args, &mut i, "--weights")?.to_string(); }
            "--quant" => { quant_str = next_arg(args, &mut i, "--quant")?.to_string(); }
            "--emb-surgery" => { emb_surgery = next_arg(args, &mut i, "--emb-surgery")?.to_string(); }
            "--streaming" => { streaming = true; }
            "--no-governor" => { no_governor = true; }
            "--verbose" | "-v" => { verbose = true; }
            _ => {}
        }
        i += 1;
    }

    // An unknown `--quant` value is an error up front (for RWKV it used to mean "auto").
    let quant_override = parse_quant_override(&quant_str)?;

    // Hardware governor (R-HW1)
    let governor = crate::infrastructure::governor::HardwareGovernor::new(!no_governor);
    governor.preflight().map_err(|e| AzError::Format(format!("governor: {}", e)))?;
    governor.start_watchdog();

    // Batch mode (R-100 lockstep): --input-dir + --output-dir
    if !input_dir.is_empty() {
        if output_dir.is_empty() {
            return Err(AzError::Parse {
                context: "--output-dir".into(), value: "(required with --input-dir)".into(),
            });
        }
        let opts = crate::application::lockstep::BatchOptions {
            slots: jobs, weights_dir, quant: quant_str, emb_surgery, max_bytes: 0,
            bias_lr: DEFAULT_BIAS_LR, ngram_scale: DEFAULT_NGRAM_SCALE, mix_eta: DEFAULT_MIX_ETA,
            e8e9_mode: String::new(), shuffle_mode: String::new(), delta_mode: String::new(),
            backbone: String::new(), reset_every: String::new(),
        };
        let contract = batch_numeric_contract(&input_dir)?;
        model_loader::set_process_contract(contract);
        return crate::application::lockstep::decompress_dir(&input_dir, &output_dir, &opts, Some(&governor));
    }

    if input_path.is_empty() || output_path.is_empty() {
        return Err(AzError::Parse {
            context: "--input/--output".to_string(), value: "(missing)".to_string(),
        });
    }

    let mut timer = PhaseTimer::new();

    timer.start("read");
    let data = crate::domain::error::read_file(&input_path)?;

    validate_magic(&data)?;
    let hdr = parse_header(&data)?;
    let (stream, stored_crc) = extract_stream_and_crc_v(&data, hdr.header_size, hdr.version)?;

    eprintln!("[decompress] format: RDKT v{}", hdr.version);
    if let Some(tc) = hdr.token_count {
        eprintln!("[decompress] compressed: {} bytes, original: {} bytes, {} tokens",
                  data.len(), hdr.total_bytes, tc);
    } else {
        eprintln!("[decompress] compressed: {} bytes, original: {} bytes (v4, no token count)",
                  data.len(), hdr.total_bytes);
    }
    eprintln!("[decompress] hyperparams: lr={}, ngram_scale={}, mix_eta={}",
              hdr.bias_lr, hdr.ngram_scale, hdr.mix_eta);
    if !hdr.emb_surgery.is_empty() {
        eprintln!("[decompress] emb-surgery: {} (from header)", hdr.emb_surgery);
    }
    if hdr.delta_stride > 0 {
        eprintln!("[decompress] delta: will decode stride={} after CRC", hdr.delta_stride);
    }
    if hdr.shuffle_stride > 1 {
        eprintln!("[decompress] shuffle: will unshuffle stride={} after decode", hdr.shuffle_stride);
    }
    if hdr.e8e9 {
        eprintln!("[decompress] E8E9: will apply inverse transform after decode");
    }
    let skip_threshold = hdr.skip_threshold;
    let entropy_thr_f = skip_threshold as f32 * 0.1;
    let mut skip_count: usize = 0;
    let mut consec_skips: usize = 0;
    const MAX_CONSEC_SKIP: usize = 3;
    if skip_threshold > 0 {
        eprintln!(
            "[decompress] entropy-gate: enabled (thr={:.1} bits)",
            entropy_thr_f
        );
    }
    if let Some(crc) = stored_crc {
        eprintln!("[decompress] CRC-32: {:08X} (will verify)", crc);
    } else {
        eprintln!("[decompress] CRC-32: absent (v2 format, no integrity check)");
    }

    // Resolve emb-surgery: header takes precedence over CLI flag
    let effective_surgery = if !hdr.emb_surgery.is_empty() {
        if !emb_surgery.is_empty() && emb_surgery != hdr.emb_surgery {
            eprintln!("[decompress] WARNING: CLI --emb-surgery '{}' \
                overridden by header '{}'", emb_surgery, hdr.emb_surgery);
        }
        hdr.emb_surgery.clone()
    } else {
        emb_surgery.clone()
    };

    // Backbone from header (R-039)
    eprintln!("[decompress] backbone: {}", hdr.backbone);

    // Weight profile from header (R-099): a conflicting --quant fails here,
    // before any model load or decoding (never surfaces as a CRC mismatch).
    let mamba_profile = resolve_decompress_profile(&quant_str, &hdr)?;
    if matches!(hdr.backbone, BackboneChoice::Mamba | BackboneChoice::MambaByte) {
        eprintln!("[decompress] weight profile: {} (from header)", mamba_profile);
    }

    timer.start("model_load");
    let (mut model, tokenizer) = model_loader::load_dyn_model(
        hdr.backbone, &weights_dir, quant_override, mamba_profile,
    );
    if model.weight_profile() != mamba_profile {
        return Err(AzError::Format(format!(
            "loaded weight profile {} != header profile {}", model.weight_profile(), mamba_profile
        )));
    }
    // Numeric contract from header (R-107): selects the FMA or plain GEMV kernels.
    model.set_numeric_contract(hdr.numeric_contract).map_err(AzError::Format)?;
    eprintln!("[decompress] numeric contract: {} ({}, from header)",
        hdr.numeric_contract.header_code(), hdr.numeric_contract.name());
    let v = model.vocab_size();

    if !effective_surgery.is_empty() {
        model.embedding_surgery(&effective_surgery);
    }

    timer.start("decode");
    let mut cm = CmEnsemble::new(v, hdr.ngram_scale, hdr.bias_lr, hdr.mix_eta, hdr.enhanced_cm);
    let mut dec = StreamDecoder::new(hdr.coder, stream);

    let mut state = model.create_state();
    state.set_reset_every(hdr.reset_every()); // R-108: period from the header
    let mut scratch = model.create_scratch();
    let mut logits = vec![0.0f32; v];

    let mut ensemble_buf = vec![0.0f32; v];
    let mut probs_buf = vec![0.0f32; v];

    eprintln!("[decompress] decoding ...");
    let t_start = std::time::Instant::now();

    let total_bytes = hdr.total_bytes;
    let mut t: usize = 0;

    // Streaming mode (R-014): write bytes progressively to disk via BufWriter.
    // Reduces peak memory from O(file_size) to O(buffer_size).
    // CRC computed incrementally; output deleted on verification failure.
    let mut writer: Option<std::io::BufWriter<std::fs::File>> = if streaming
        && hdr.token_count.is_none()
    {
        let f = std::fs::File::create(&output_path)
            .map_err(|e| AzError::Io { path: output_path.clone(), source: e })?;
        eprintln!("[decompress] streaming mode: writing progressively to {}", output_path);
        Some(std::io::BufWriter::new(f))
    } else {
        if streaming && hdr.token_count.is_some() {
            eprintln!("[decompress] WARNING: --streaming ignored for v2/v3 format");
        }
        None
    };
    let is_streaming = writer.is_some();

    let mut output_bytes: Vec<u8> = if is_streaming {
        Vec::new()
    } else {
        Vec::with_capacity(total_bytes)
    };
    let mut crc_state = crc32::CRC32_INIT;
    let mut bytes_written: usize = 0;

    if let Some(token_count) = hdr.token_count {
        // v2/v3 path: token-count driven loop (batch only)
        let mut decoded_tokens: Vec<u32> = Vec::with_capacity(token_count);
        for t in 0..token_count {
            let tok = if t == 0 {
                let cdf = Cdf::uniform(v);
                decode_checked(&mut dec, &cdf, v, t)?
            } else {
                cm.compute_biases(None);
                cm.combine_into(&mut ensemble_buf, &logits);
                let cdf = cdf_from_logits_with(&ensemble_buf, hdr.numeric_contract, hdr.coder);
                let sym = decode_checked(&mut dec, &cdf, v, t)?;
                softmax_into(&ensemble_buf, &mut probs_buf);
                cm.update(&probs_buf, sym as usize);
                sym
            };
            decoded_tokens.push(tok);
            cm.observe(tok);
            model.forward_into(tok as usize, &mut state, &mut scratch, &mut logits);

            if t > 0 && t % 100 == 0 {
                governor.apply()
                    .map_err(|e| AzError::Format(e))?;
            }
            if t > 0 && (t % 1000 == 0 || t == token_count - 1) {
                let elapsed = t_start.elapsed().as_secs_f64();
                eprint!("\r[decompress] {:.1}% | {} tokens | {:.1} tok/s   ",
                        100.0 * t as f64 / token_count as f64, t, t as f64 / elapsed);
            }
        }
        eprintln!();
        for &tok in &decoded_tokens {
            let token_bytes = tokenizer.decode_token(tok);
            output_bytes.extend_from_slice(token_bytes);
            crc_state = crc32::crc32_update(crc_state, token_bytes);
        }
        bytes_written = output_bytes.len();
        t = token_count;
    } else {
        // v4 path: byte-count driven, interleaved decode+detokenize
        loop {
            let mut gated = false;
            let tok = if t == 0 {
                let cdf = Cdf::uniform(v);
                decode_checked(&mut dec, &cdf, v, t)?
            } else {
                cm.compute_biases(None);

                // R-077: entropy gate — identical to compress path.
                let cm_h = cm.cm_only_entropy_with(&mut ensemble_buf, hdr.numeric_contract);
                let do_gate = skip_threshold > 0
                    && consec_skips < MAX_CONSEC_SKIP
                    && cm_h < entropy_thr_f;

                if do_gate {
                    gated = true;
                } else {
                    cm.combine_into(&mut ensemble_buf, &logits);
                }
                let cdf = cdf_from_logits_with(&ensemble_buf, hdr.numeric_contract, hdr.coder);
                let sym = decode_checked(&mut dec, &cdf, v, t)?;
                softmax_into(&ensemble_buf, &mut probs_buf);
                cm.update(&probs_buf, sym as usize);
                sym
            };

            let token_bytes = tokenizer.decode_token(tok);
            if let Some(ref mut w) = writer {
                use std::io::Write;
                w.write_all(token_bytes)
                    .map_err(|e| AzError::Io {
                        path: output_path.clone(), source: e,
                    })?;
            } else {
                output_bytes.extend_from_slice(token_bytes);
            }
            crc_state = crc32::crc32_update(crc_state, token_bytes);
            bytes_written += token_bytes.len();

            if bytes_written >= total_bytes {
                t += 1;
                break;
            }

            cm.observe(tok);

            if gated {
                skip_count += 1;
                consec_skips += 1;
            } else {
                model.forward_into(
                    tok as usize, &mut state, &mut scratch, &mut logits,
                );
                consec_skips = 0;
            }
            t += 1;
            check_token_budget(t, bytes_written, total_bytes)?;

            if t % 100 == 0 {
                governor.apply()
                    .map_err(|e| AzError::Format(e))?;
            }
            if t % 1000 == 0 {
                let elapsed = t_start.elapsed().as_secs_f64();
                let pct = 100.0 * bytes_written as f64 / total_bytes as f64;
                eprint!(
                    "\r[decompress] {:.1}% | {} tokens | {:.1} tok/s   ",
                    pct, t, t as f64 / elapsed
                );
            }
        }
        eprintln!();
    }

    if skip_threshold > 0 && t > 0 {
        let skip_pct = 100.0 * skip_count as f64 / t.max(1) as f64;
        eprintln!(
            "[decompress] entropy-gate skipped {} / {} forward passes ({:.1}%)",
            skip_count, t, skip_pct
        );
    }

    // R-059: report activation sparsity
    if let Some((total, near_zero)) = model_loader::DynModel::mamba_sparsity(&scratch) {
        if total > 0 {
            let pct = 100.0 * near_zero as f64 / total as f64;
            eprintln!("[decompress] gated sparsity: {}/{} near-zero ({:.1}%)",
                      near_zero, total, pct);
        }
    }

    // Flush streaming writer before verification
    if let Some(ref mut w) = writer {
        use std::io::Write;
        w.flush().map_err(|e| AzError::Io { path: output_path.clone(), source: e })?;
    }
    drop(writer);

    timer.start("verify");
    if bytes_written != total_bytes {
        if is_streaming { let _ = std::fs::remove_file(&output_path); }
        return Err(AzError::Integrity(format!(
            "size mismatch: decoded {} bytes, expected {}", bytes_written, total_bytes
        )));
    }

    let actual_crc = crc32::crc32_finalize(crc_state);
    if let Some(expected_crc) = stored_crc {
        if actual_crc != expected_crc {
            if is_streaming { let _ = std::fs::remove_file(&output_path); }
            return Err(AzError::Integrity(format!(
                "CRC-32 mismatch: expected {:08X}, got {:08X} — file or weights corrupted",
                expected_crc, actual_crc
            )));
        }
        eprintln!("[decompress] CRC-32: {:08X} (verified OK)", actual_crc);
    }

    // Delta decode (R-030): reverse byte-level differences
    if hdr.delta_stride > 0 {
        let stride = hdr.delta_stride as usize;
        if is_streaming {
            let streamed = crate::domain::error::read_file(&output_path)?;
            let restored = crate::domain::delta::delta_decode(&streamed, stride);
            crate::domain::error::write_file(&output_path, &restored)?;
            eprintln!("[decompress] delta: inverse applied stride={} (streaming rewrite)", stride);
        } else {
            output_bytes = crate::domain::delta::delta_decode(&output_bytes, stride);
            eprintln!("[decompress] delta: inverse applied stride={}", stride);
        }
    }

    // Byte-plane unshuffle (R-029): reverse stride transposition
    if hdr.shuffle_stride > 1 {
        let stride = hdr.shuffle_stride as usize;
        if is_streaming {
            let streamed = crate::domain::error::read_file(&output_path)?;
            let restored = crate::domain::byte_shuffle::byte_unshuffle(&streamed, stride);
            crate::domain::error::write_file(&output_path, &restored)?;
            eprintln!("[decompress] shuffle: inverse applied stride={} (streaming rewrite)", stride);
        } else {
            output_bytes = crate::domain::byte_shuffle::byte_unshuffle(&output_bytes, stride);
            eprintln!("[decompress] shuffle: inverse applied stride={}", stride);
        }
    }

    // E8E9 inverse transform (R-027): restore original bytes if E8E9 was applied
    if hdr.e8e9 {
        if is_streaming {
            // Streaming mode: read back, inverse, rewrite
            let streamed = crate::domain::error::read_file(&output_path)?;
            let restored = crate::domain::preprocess::e8e9_decode(&streamed);
            crate::domain::error::write_file(&output_path, &restored)?;
            eprintln!("[decompress] E8E9: inverse transform applied (streaming rewrite)");
        } else {
            output_bytes = crate::domain::preprocess::e8e9_decode(&output_bytes);
            eprintln!("[decompress] E8E9: inverse transform applied");
        }
    }

    if !is_streaming {
        timer.start("write");
        crate::domain::error::write_file(&output_path, &output_bytes)?;
    }
    timer.stop();

    let total_time = timer.total_secs();
    eprintln!();
    eprintln!("[decompress] output: {} ({} bytes{})", output_path, bytes_written,
              if is_streaming { ", streamed" } else { "" });
    eprintln!("[decompress] time: {:.1}s ({:.1} tok/s)", total_time, t as f64 / total_time);
    eprintln!("[decompress] done.");

    if verbose {
        timer.report("decompress");
        eprintln!("[decompress] timing_json: {}", timer.to_json());
    }
    Ok(())
}

pub fn cmd_hybrid_eval(args: &[String]) -> AzResult<()> {
    let mut input_path = "data/enwik8".to_string();
    let mut weights_dir = "weights/rwkv7-0.1b".to_string();
    let mut max_bytes: usize = 0;
    let mut bias_lr: f32 = 0.30;
    let mut ngram_scale: f32 = 0.5;
    let mut mix_eta: f32 = 0.01;
    let mut tau: f32 = 0.0;
    let mut log_path = String::new();
    let mut emb_surgery = String::new();
    let mut quant_str = String::new();
    let mut verbose = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = next_arg(args, &mut i, "--input")?.to_string(); }
            "--weights" => { weights_dir = next_arg(args, &mut i, "--weights")?.to_string(); }
            "--bytes" => { max_bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?; }
            "--lr" => { bias_lr = parse_arg(next_arg(args, &mut i, "--lr")?, "--lr")?; }
            "--ngram-scale" => { ngram_scale = parse_arg(next_arg(args, &mut i, "--ngram-scale")?, "--ngram-scale")?; }
            "--mix-eta" => { mix_eta = parse_arg(next_arg(args, &mut i, "--mix-eta")?, "--mix-eta")?; }
            "--tau" => { tau = parse_arg(next_arg(args, &mut i, "--tau")?, "--tau")?; }
            "--log" => { log_path = next_arg(args, &mut i, "--log")?.to_string(); }
            "--emb-surgery" => { emb_surgery = next_arg(args, &mut i, "--emb-surgery")?.to_string(); }
            "--quant" => { quant_str = next_arg(args, &mut i, "--quant")?.to_string(); }
            "--verbose" | "-v" => { verbose = true; }
            _ => {}
        }
        i += 1;
    }

    let mut timer = PhaseTimer::new();

    timer.start("read");
    let raw_bytes = crate::domain::error::read_file(&input_path)?;
    let total_bytes = if max_bytes > 0 { max_bytes.min(raw_bytes.len()) } else { raw_bytes.len() };
    let input_slice = &raw_bytes[..total_bytes];
    eprintln!("[hybrid-eval] input: {} ({} bytes)", input_path, total_bytes);

    timer.start("model_load");
    let quant_override = parse_quant_override(&quant_str)?;
    let (mut model, tokenizer) = model_loader::load_model_and_tokenizer_with_quant(&weights_dir, quant_override);
    let v = model.vocab_size();

    if !emb_surgery.is_empty() {
        model.embedding_surgery(&emb_surgery);
    }

    timer.start("tokenize");
    let tokens = tokenizer.encode(input_slice);
    eprintln!("[hybrid-eval] tokenized: {} tokens ({:.2} bytes/token)",
              tokens.len(), total_bytes as f64 / tokens.len() as f64);

    let mut cm = CmEnsemble::new(v, ngram_scale, bias_lr, mix_eta, true);
    if tau > 0.0 { cm = cm.with_bias_decay(tau); }

    let mut state = model.create_state();
    let mut scratch = model.create_scratch();
    let mut logits = vec![0.0f32; v];
    let mut ce_bits = 0.0f64;

    let mut ensemble_buf = vec![0.0f32; v];
    let mut probs_buf = vec![0.0f32; v];

    let mut logger = if !log_path.is_empty() {
        Some(JsonLogger::new(&log_path, total_bytes))
    } else {
        None
    };

    timer.start("evaluate");
    eprintln!("[hybrid-eval] evaluating ...");
    let t_start = std::time::Instant::now();

    for t in 0..tokens.len() {
        let tok = tokens[t] as usize;

        if t == 0 {
            ce_bits += -(1.0f64 / v as f64).log2();
        } else {
            let h = entropy_from_logits(&logits);
            cm.compute_biases(Some(h));
            cm.combine_into(&mut ensemble_buf, &logits);

            softmax_into(&ensemble_buf, &mut probs_buf);
            let prob = probs_buf[tok] as f64;
            ce_bits += -prob.max(1e-30).log2();

            if let Some(ref mut lg) = logger {
                let token_bytes = tokenizer.decode_token(tokens[t]).len();
                let (eff_lr, ema_surp) = cm.bias.telemetry();
                let snap = LogSnapshot {
                    w_ngram: cm.mixer.w_ngram,
                    w_bias: cm.mixer.w_bias,
                    eff_lr,
                    ema_surprise: ema_surp,
                };
                lg.record_token(token_bytes, prob, &snap);
            }

            cm.update(&probs_buf, tok);
        }

        cm.observe(tok as u32);
        model.forward_into(tok, &mut state, &mut scratch, &mut logits);

        if t > 0 && (t % 1000 == 0 || t == tokens.len() - 1) {
            let elapsed = t_start.elapsed().as_secs_f64();
            let bpb = ce_bits / total_bytes as f64;
            eprint!("\r[hybrid-eval] {:.1}% | {} tokens | BPB {:.4} | {:.1} tok/s   ",
                    100.0 * t as f64 / tokens.len() as f64, t, bpb, t as f64 / elapsed);
        }
    }
    timer.stop();

    if let Some(ref mut lg) = logger {
        let (eff_lr, ema_surp) = cm.bias.telemetry();
        let snap = LogSnapshot {
            w_ngram: cm.mixer.w_ngram, w_bias: cm.mixer.w_bias,
            eff_lr, ema_surprise: ema_surp,
        };
        lg.finalize(&snap);
    }

    let total_time = timer.total_secs();
    let bpb = ce_bits / total_bytes as f64;

    eprintln!();
    eprintln!();
    eprintln!("[hybrid-eval] results:");
    eprintln!("  input:   {} ({} bytes, {} tokens)", input_path, total_bytes, tokens.len());
    eprintln!("  BPB:     {:.6}", bpb);
    eprintln!("  mixer:   w_ngram={:.4}, w_bias={:.4}", cm.mixer.w_ngram, cm.mixer.w_bias);
    eprintln!("  time:    {:.1}s ({:.1} tok/s)", total_time, tokens.len() as f64 / total_time);
    if !log_path.is_empty() {
        eprintln!("  log:     {}", log_path);
    }

    if verbose {
        timer.report("hybrid-eval");
        eprintln!("[hybrid-eval] timing_json: {}", timer.to_json());
    }
    Ok(())
}

pub fn cmd_baseline(args: &[String]) -> AzResult<()> {
    let mut input_path = "data/enwik8".to_string();
    let mut weights_dir = "weights/rwkv7-0.1b".to_string();
    let mut max_bytes: usize = 0;
    let mut log_path = String::new();
    let mut quant_str = String::new();
    let mut emb_surgery = String::new();
    let mut verbose = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = next_arg(args, &mut i, "--input")?.to_string(); }
            "--weights" => { weights_dir = next_arg(args, &mut i, "--weights")?.to_string(); }
            "--bytes" => { max_bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?; }
            "--log" => { log_path = next_arg(args, &mut i, "--log")?.to_string(); }
            "--quant" => { quant_str = next_arg(args, &mut i, "--quant")?.to_string(); }
            "--emb-surgery" => { emb_surgery = next_arg(args, &mut i, "--emb-surgery")?.to_string(); }
            "--verbose" | "-v" => { verbose = true; }
            _ => {}
        }
        i += 1;
    }

    let mut timer = PhaseTimer::new();

    timer.start("read");
    let raw_bytes = crate::domain::error::read_file(&input_path)?;
    let total_bytes = if max_bytes > 0 { max_bytes.min(raw_bytes.len()) } else { raw_bytes.len() };
    let input_slice = &raw_bytes[..total_bytes];
    eprintln!("[baseline] input: {} ({} bytes)", input_path, total_bytes);

    timer.start("model_load");
    let quant_override = parse_quant_override(&quant_str)?;
    let (mut model, tokenizer) = model_loader::load_model_and_tokenizer_with_quant(&weights_dir, quant_override);
    let v = model.vocab_size();

    if !emb_surgery.is_empty() {
        model.embedding_surgery(&emb_surgery);
    }

    timer.start("tokenize");
    let tokens = tokenizer.encode(input_slice);
    eprintln!("[baseline] tokenized: {} tokens ({:.2} bytes/token)",
              tokens.len(), total_bytes as f64 / tokens.len() as f64);

    let mut state = model.create_state();
    let mut scratch = model.create_scratch();
    let mut logits = vec![0.0f32; v];
    let mut ce_bits = 0.0f64;

    // Pre-allocated buffer for zero-alloc baseline loop (R-019)
    let mut probs_buf = vec![0.0f32; v];

    let mut logger = if !log_path.is_empty() {
        Some(JsonLogger::new(&log_path, total_bytes))
    } else {
        None
    };

    timer.start("evaluate");
    eprintln!("[baseline] evaluating (RWKV-only, no ensemble) ...");
    let t_start = std::time::Instant::now();

    for t in 0..tokens.len() {
        let tok = tokens[t] as usize;

        if t == 0 {
            ce_bits += -(1.0f64 / v as f64).log2();
        } else {
            softmax_into(&logits, &mut probs_buf);
            let prob = probs_buf[tok] as f64;
            ce_bits += -prob.max(1e-30).log2();

            if let Some(ref mut lg) = logger {
                let token_bytes = tokenizer.decode_token(tokens[t]).len();
                lg.record_token(token_bytes, prob, &LogSnapshot::default());
            }
        }

        model.forward_into(tok, &mut state, &mut scratch, &mut logits);

        if t > 0 && (t % 1000 == 0 || t == tokens.len() - 1) {
            let elapsed = t_start.elapsed().as_secs_f64();
            let bpb = ce_bits / total_bytes as f64;
            eprint!("\r[baseline] {:.1}% | {} tokens | BPB {:.4} | {:.1} tok/s   ",
                    100.0 * t as f64 / tokens.len() as f64, t, bpb, t as f64 / elapsed);
        }
    }
    timer.stop();

    if let Some(ref mut lg) = logger {
        lg.finalize(&LogSnapshot::default());
    }

    let total_time = timer.total_secs();
    let bpb = ce_bits / total_bytes as f64;

    eprintln!();
    eprintln!();
    eprintln!("[baseline] results:");
    eprintln!("  input: {} ({} bytes, {} tokens)", input_path, total_bytes, tokens.len());
    eprintln!("  BPB:   {:.6} (RWKV-only, no ensemble)", bpb);
    eprintln!("  time:  {:.1}s ({:.1} tok/s)", total_time, tokens.len() as f64 / total_time);
    if !log_path.is_empty() {
        eprintln!("  log:   {}", log_path);
    }

    if verbose {
        timer.report("baseline");
        eprintln!("[baseline] timing_json: {}", timer.to_json());
    }
    Ok(())
}

pub fn cmd_cm_eval(args: &[String]) -> AzResult<()> {
    let mut weights_dir = "weights/rwkv7-0.1b".to_string();
    let mut output_path = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => { weights_dir = next_arg(args, &mut i, "--weights")?.to_string(); }
            "--output" => { output_path = next_arg(args, &mut i, "--output")?.to_string(); }
            _ => {}
        }
        i += 1;
    }

    if output_path.is_empty() {
        return Err(AzError::Parse {
            context: "--output".to_string(), value: "(missing)".to_string(),
        });
    }

    let (model, _) = model_loader::load_model_and_tokenizer(&weights_dir);
    model.spectral_profile(&output_path);
    Ok(())
}

pub fn cmd_mamba_eval(args: &[String]) -> AzResult<()> {
    use crate::infrastructure::mamba::model::MambaModel;
    use crate::infrastructure::mamba::tokenizer::BpeTokenizer;

    let mut input_path = "data/enwik8".to_string();
    let mut weights_dir = "weights/mamba-130m".to_string();
    let mut max_bytes: usize = 0;
    let mut prune_frac: f32 = 0.0;
    let mut highway_start: usize = 0;
    let mut highway_thr: f32 = 0.01;
    let mut resync_interval: usize = 32;
    let mut reset_every: u64 = 0; // R-108 sweeps: backbone-only eval with a periodic reset

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = next_arg(args, &mut i, "--input")?.to_string(); }
            "--weights" => { weights_dir = next_arg(args, &mut i, "--weights")?.to_string(); }
            "--reset-every" => {
                reset_every = parse_arg(next_arg(args, &mut i, "--reset-every")?, "--reset-every")?;
            }
            "--bytes" => {
                max_bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?;
            }
            "--prune" => {
                prune_frac = parse_arg(next_arg(args, &mut i, "--prune")?, "--prune")?;
            }
            "--highway" => {
                highway_start = parse_arg(next_arg(args, &mut i, "--highway")?, "--highway")?;
            }
            "--highway-thr" => {
                highway_thr = parse_arg(next_arg(args, &mut i, "--highway-thr")?, "--highway-thr")?;
            }
            "--resync" => {
                resync_interval = parse_arg(next_arg(args, &mut i, "--resync")?, "--resync")?;
            }
            _ => {}
        }
        i += 1;
    }

    let raw_bytes = crate::domain::error::read_file(&input_path)?;
    let total_bytes = if max_bytes > 0 {
        max_bytes.min(raw_bytes.len())
    } else {
        raw_bytes.len()
    };
    let input_slice = &raw_bytes[..total_bytes];
    eprintln!("[mamba-eval] input: {} ({} bytes)", input_path, total_bytes);

    let weights_path = std::path::Path::new(&weights_dir);
    let mut model = MambaModel::load(weights_path);
    if prune_frac > 0.0 {
        model.apply_column_pruning(prune_frac);
    }
    if highway_start > 0 {
        model.enable_highway(highway_start, highway_thr, resync_interval);
        eprintln!(
            "[mamba-eval] highway: layers >= {} (thr={}, resync={})",
            highway_start, highway_thr, resync_interval,
        );
    }
    let tokenizer = BpeTokenizer::load(weights_path);
    let v = model.config.vocab_size;

    let tokens = tokenizer.encode(input_slice);
    eprintln!(
        "[mamba-eval] tokenized: {} tokens ({:.2} bytes/token)",
        tokens.len(), total_bytes as f64 / tokens.len() as f64
    );

    let mut state = model.create_state();
    state.set_reset_every(reset_every);
    let mut scratch = model.create_scratch();
    let mut logits = vec![0.0f32; v];
    let mut probs_buf = vec![0.0f32; v];
    let mut ce_bits = 0.0f64;

    eprintln!("[mamba-eval] evaluating (Mamba-only, no ensemble, reset every {} tokens) ...", reset_every);
    let t_start = std::time::Instant::now();

    for t in 0..tokens.len() {
        let tok = tokens[t] as usize;

        if t == 0 {
            ce_bits += -(1.0f64 / v as f64).log2();
        } else {
            softmax_into(&logits, &mut probs_buf);
            let prob = probs_buf[tok] as f64;
            ce_bits += -prob.max(1e-30).log2();
        }

        model.forward_into(tok, &mut state, &mut scratch, &mut logits);

        if t > 0 && (t % 500 == 0 || t == tokens.len() - 1) {
            let elapsed = t_start.elapsed().as_secs_f64();
            let bpb = ce_bits / total_bytes as f64;
            eprint!(
                "\r[mamba-eval] {:.1}% | {} tokens | BPB {:.4} | {:.1} tok/s   ",
                100.0 * t as f64 / tokens.len() as f64, t, bpb,
                t as f64 / elapsed
            );
        }
    }

    let total_time = t_start.elapsed().as_secs_f64();
    let bpb = ce_bits / total_bytes as f64;

    eprintln!();
    eprintln!();
    eprintln!("[mamba-eval] results:");
    eprintln!("  input: {} ({} bytes, {} tokens)", input_path, total_bytes, tokens.len());
    eprintln!("  BPB:   {:.6} (Mamba-only, no ensemble)", bpb);
    eprintln!(
        "  time:  {:.1}s ({:.1} tok/s)",
        total_time, tokens.len() as f64 / total_time
    );
    // R-059/R-061: report sparsity
    if scratch.sparsity_total_channels > 0 {
        let pct = 100.0 * scratch.sparsity_near_zero as f64
            / scratch.sparsity_total_channels as f64;
        eprintln!(
            "  gated sparsity: {}/{} near-zero ({:.1}%)",
            scratch.sparsity_near_zero, scratch.sparsity_total_channels, pct,
        );
    }
    // R-062: highway stats
    if scratch.highway_layers_skipped > 0 {
        let total = scratch.highway_layers_run + scratch.highway_layers_skipped;
        let pct = 100.0 * scratch.highway_layers_skipped as f64 / total as f64;
        eprintln!(
            "  highway: {}/{} layers skipped ({:.1}%)",
            scratch.highway_layers_skipped, total, pct,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: build a minimal valid AZTH v3 file from parts.
    fn make_azth_v3(total_bytes: u32, token_count: u32, stream: &[u8], crc: u32) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC_V3);
        buf.extend_from_slice(&total_bytes.to_le_bytes());
        buf.extend_from_slice(&token_count.to_le_bytes());
        buf.extend_from_slice(&0.30f32.to_le_bytes()); // bias_lr
        buf.extend_from_slice(&0.50f32.to_le_bytes()); // ngram_scale
        buf.extend_from_slice(&0.01f32.to_le_bytes()); // mix_eta
        buf.extend_from_slice(stream);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Helper: build a minimal valid AZTH v2 file (no CRC).
    fn make_azth_v2(total_bytes: u32, token_count: u32, stream: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"AZTH\x02\x00\x00\x00");
        buf.extend_from_slice(&total_bytes.to_le_bytes());
        buf.extend_from_slice(&token_count.to_le_bytes());
        buf.extend_from_slice(&0.30f32.to_le_bytes());
        buf.extend_from_slice(&0.50f32.to_le_bytes());
        buf.extend_from_slice(&0.01f32.to_le_bytes());
        buf.extend_from_slice(stream);
        buf
    }

    /// Helper: build AZTH v4 file with default hyperparams.
    fn make_azth_v4_default(total_bytes: u32, stream: &[u8], crc: u32) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC_V4);
        buf.extend_from_slice(&total_bytes.to_le_bytes());
        buf.push(0x00); // flags: defaults
        buf.extend_from_slice(stream);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Helper: build AZTH v4 file with custom hyperparams.
    fn make_azth_v4_custom(
        total_bytes: u32, bias_lr: f32, ngram_scale: f32, mix_eta: f32,
        stream: &[u8], crc: u32,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC_V4);
        buf.extend_from_slice(&total_bytes.to_le_bytes());
        buf.push(V4_FLAG_CUSTOM_HP); // flags: custom HP
        buf.extend_from_slice(&bias_lr.to_le_bytes());
        buf.extend_from_slice(&ngram_scale.to_le_bytes());
        buf.extend_from_slice(&mix_eta.to_le_bytes());
        buf.extend_from_slice(stream);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    // --- validate_magic ---

    #[test]
    fn validate_magic_accepts_v2() {
        let data = make_azth_v2(100, 10, &[0u8; 16]);
        assert_eq!(validate_magic(&data).unwrap(), 2);
    }

    #[test]
    fn validate_magic_accepts_v3() {
        let data = make_azth_v3(100, 10, &[0u8; 16], 0);
        assert_eq!(validate_magic(&data).unwrap(), 3);
    }

    #[test]
    fn validate_magic_accepts_v4() {
        let data = make_azth_v4_default(100, &[0u8; 16], 0);
        assert_eq!(validate_magic(&data).unwrap(), 4);
    }

    #[test]
    fn validate_magic_accepts_v4_custom() {
        let data = make_azth_v4_custom(100, 0.5, 0.5, 0.5, &[0u8; 8], 0);
        assert_eq!(validate_magic(&data).unwrap(), 4);
    }

    #[test]
    fn validate_magic_rejects_short() {
        assert!(validate_magic(&[0u8; 7]).is_err());
    }

    #[test]
    fn validate_magic_rejects_v4_too_short() {
        // 12 bytes — valid magic but too short for v4 (needs 13)
        let mut data = vec![0u8; 12];
        data[..8].copy_from_slice(MAGIC_V4);
        assert!(validate_magic(&data).is_err());
    }

    #[test]
    fn validate_magic_rejects_bad_prefix() {
        let mut data = vec![0u8; 32];
        data[..4].copy_from_slice(b"NOPE");
        assert!(validate_magic(&data).is_err());
    }

    #[test]
    fn validate_magic_rdkt_and_legacy() {
        let mut data = vec![0u8; 32];
        data[..8].copy_from_slice(MAGIC_V5);
        assert_eq!(&data[..4], b"RDKT");
        assert_eq!(validate_magic(&data).unwrap(), 5);
        data[..4].copy_from_slice(LEGACY_MAGIC);
        assert_eq!(validate_magic(&data).unwrap(), 5, "legacy AZTH v5 must still be read");
        for v in [2u8, 3, 4] {
            data[4] = v;
            assert_eq!(validate_magic(&data).unwrap(), v, "legacy AZTH v{}", v);
            data[..4].copy_from_slice(FORMAT_MAGIC);
            assert!(validate_magic(&data).is_err(), "RDKT v{} never existed", v);
            data[..4].copy_from_slice(LEGACY_MAGIC);
        }
        assert_eq!(strip_archive_ext("a.txt.rdkt"), "a.txt");
        assert_eq!(strip_archive_ext("a.txt.azth"), "a.txt");
        assert!(has_archive_ext(std::path::Path::new("x.azth")) && has_archive_ext(std::path::Path::new("x.rdkt")));
        assert!(!has_archive_ext(std::path::Path::new("x.txt")));
    }

    #[test]
    fn validate_magic_rejects_bad_version() {
        let mut data = make_azth_v3(100, 10, &[0u8; 8], 0);
        data[4] = 99;
        assert!(validate_magic(&data).is_err());
    }

    // --- parse_header ---

    #[test]
    fn parse_header_v3() {
        let file = make_azth_v3(500, 42, &[0u8; 8], 0);
        let hdr = parse_header(&file).unwrap();
        assert_eq!(hdr.version, 3);
        assert_eq!(hdr.total_bytes, 500);
        assert_eq!(hdr.token_count, Some(42));
        assert!((hdr.bias_lr - 0.30).abs() < 1e-6);
        assert_eq!(hdr.header_size, HEADER_SIZE);
    }

    #[test]
    fn parse_header_v4_default() {
        let file = make_azth_v4_default(1234, &[0u8; 8], 0);
        let hdr = parse_header(&file).unwrap();
        assert_eq!(hdr.version, 4);
        assert_eq!(hdr.total_bytes, 1234);
        assert_eq!(hdr.token_count, None);
        assert_eq!(hdr.bias_lr.to_bits(), DEFAULT_BIAS_LR.to_bits());
        assert_eq!(hdr.ngram_scale.to_bits(), DEFAULT_NGRAM_SCALE.to_bits());
        assert_eq!(hdr.mix_eta.to_bits(), DEFAULT_MIX_ETA.to_bits());
        assert_eq!(hdr.header_size, V4_HEADER_BASE);
    }

    #[test]
    fn parse_header_v4_custom() {
        let file = make_azth_v4_custom(999, 0.5, 0.7, 0.02, &[0u8; 8], 0);
        let hdr = parse_header(&file).unwrap();
        assert_eq!(hdr.version, 4);
        assert_eq!(hdr.total_bytes, 999);
        assert_eq!(hdr.token_count, None);
        assert!((hdr.bias_lr - 0.5).abs() < 1e-6);
        assert!((hdr.ngram_scale - 0.7).abs() < 1e-6);
        assert!((hdr.mix_eta - 0.02).abs() < 1e-6);
        assert_eq!(hdr.header_size, V4_HEADER_BASE + 12);
    }

    #[test]
    fn parse_header_v4_all_flags_known() {
        // All 8 flag bits are now defined — no unknown flags possible with u8.
        let mut file = make_azth_v4_default(100, &[0u8; 8], 0);
        file[12] = V4_FLAG_ENHANCED_CM; // 0x80 is now a known flag
        assert!(parse_header(&file).is_ok());
    }

    #[test]
    fn parse_header_v4_custom_rejects_nan() {
        let file = make_azth_v4_custom(100, f32::NAN, 0.5, 0.01, &[], 0);
        assert!(parse_header(&file).is_err());
    }

    // --- uses_default_hp ---

    #[test]
    fn default_hp_detected() {
        assert!(uses_default_hp(0.30, 0.50, 0.01));
    }

    #[test]
    fn non_default_hp_detected() {
        assert!(!uses_default_hp(0.31, 0.50, 0.01));
        assert!(!uses_default_hp(0.30, 0.51, 0.01));
        assert!(!uses_default_hp(0.30, 0.50, 0.02));
    }

    // --- build_v4_header ---

    #[test]
    fn build_v4_header_default() {
        let hdr = build_v4_header(1000, 0.30, 0.50, 0.01, "", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        assert_eq!(hdr.len(), V4_HEADER_BASE);
        assert_eq!(&hdr[..8], MAGIC_V4);
        assert_eq!(u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]), 1000);
        assert_eq!(hdr[12], 0x00); // no flags
    }

    #[test]
    fn build_v4_header_custom() {
        let hdr = build_v4_header(2000, 0.5, 0.7, 0.02, "", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        assert_eq!(hdr.len(), V4_HEADER_BASE + 12);
        assert_eq!(hdr[12], V4_FLAG_CUSTOM_HP);
        let lr = f32::from_le_bytes([hdr[13], hdr[14], hdr[15], hdr[16]]);
        assert!((lr - 0.5).abs() < 1e-6);
    }

    // --- extract_stream_and_crc_v ---

    #[test]
    fn extract_v4_default_splits_correctly() {
        let stream_data = vec![0xAA, 0xBB, 0xCC];
        let crc: u32 = 0xCAFEBABE;
        let file = make_azth_v4_default(100, &stream_data, crc);
        let (stream, stored_crc) = extract_stream_and_crc_v(&file, V4_HEADER_BASE, 4).unwrap();
        assert_eq!(stream, &stream_data[..]);
        assert_eq!(stored_crc, Some(0xCAFEBABE));
    }

    #[test]
    fn extract_v4_custom_splits_correctly() {
        let stream_data = vec![0x11, 0x22];
        let crc: u32 = 0x12345678;
        let file = make_azth_v4_custom(50, 0.5, 0.5, 0.5, &stream_data, crc);
        let (stream, stored_crc) = extract_stream_and_crc_v(&file, V4_HEADER_BASE + 12, 4).unwrap();
        assert_eq!(stream, &stream_data[..]);
        assert_eq!(stored_crc, Some(0x12345678));
    }

    #[test]
    fn extract_v4_payload_shorter_than_crc_is_error() {
        let mut file = vec![0u8; V4_HEADER_BASE];
        file.extend_from_slice(&[1, 2, 3]);
        assert!(extract_stream_and_crc_v(&file, V4_HEADER_BASE, 4).is_err());
        assert!(extract_stream_and_crc_v(&file[..5], V4_HEADER_BASE, 4).is_err());
        assert!(extract_stream_and_crc_v(&file, V4_HEADER_BASE, 2).is_ok());
    }

    #[test]
    fn empty_input_is_rejected_without_panic() {
        assert!(matches!(reject_empty_input(&[]), Err(AzError::Format(_))));
        assert!(reject_empty_input(&[0]).is_ok());
    }

    #[test]
    fn token_budget_stops_zero_length_token_loop() {
        assert!(check_token_budget(3, 3, 10).is_ok());
        assert!(matches!(check_token_budget(10, 0, 10), Err(AzError::Decode { .. })));
    }

    // --- parse_hyperparams (v2/v3 legacy) ---

    #[test]
    fn parse_hyperparams_valid() {
        let file = make_azth_v3(100, 10, &[], 0);
        let (lr, scale, eta) = parse_hyperparams(&file).unwrap();
        assert!((lr - 0.30).abs() < 1e-6);
        assert!((scale - 0.50).abs() < 1e-6);
        assert!((eta - 0.01).abs() < 1e-6);
    }

    #[test]
    fn parse_hyperparams_rejects_nan() {
        let mut file = make_azth_v3(100, 10, &[], 0);
        let nan_bytes = f32::NAN.to_le_bytes();
        file[16..20].copy_from_slice(&nan_bytes);
        assert!(parse_hyperparams(&file).is_err());
    }

    #[test]
    fn parse_hyperparams_rejects_inf() {
        let mut file = make_azth_v3(100, 10, &[], 0);
        let inf_bytes = f32::INFINITY.to_le_bytes();
        file[20..24].copy_from_slice(&inf_bytes);
        assert!(parse_hyperparams(&file).is_err());
    }

    // --- extract_stream_and_crc (legacy v2/v3) ---

    #[test]
    fn extract_crc_v3_splits_correctly() {
        let stream_data = vec![0xAA, 0xBB, 0xCC, 0xDD, 0xEE];
        let crc: u32 = 0xDEADBEEF;
        let file = make_azth_v3(100, 10, &stream_data, crc);

        let (stream, stored_crc) = extract_stream_and_crc(&file, 3);
        assert_eq!(stream, &stream_data[..]);
        assert_eq!(stored_crc, Some(0xDEADBEEF));
    }

    #[test]
    fn extract_crc_v2_returns_none() {
        let stream_data = vec![0xAA, 0xBB, 0xCC];
        let file = make_azth_v2(100, 10, &stream_data);

        let (stream, stored_crc) = extract_stream_and_crc(&file, 2);
        assert_eq!(stream, &stream_data[..]);
        assert_eq!(stored_crc, None);
    }

    #[test]
    fn extract_crc_v3_empty_stream() {
        let file = make_azth_v3(0, 0, &[], 0x12345678);
        let (stream, stored_crc) = extract_stream_and_crc(&file, 3);
        assert!(stream.is_empty());
        assert_eq!(stored_crc, Some(0x12345678));
    }

    // --- CRC integrity detection ---

    #[test]
    fn crc_detects_stream_corruption() {
        let original_data = b"Hello, Redukt!";
        let crc = crc32::crc32(original_data);
        let file = make_azth_v3(original_data.len() as u32, 5, &[0xAA; 20], crc);
        let (_, stored_crc) = extract_stream_and_crc(&file, 3);

        let wrong_output = b"Hello, Redakt!";
        let actual_crc = crc32::crc32(wrong_output);
        assert_ne!(actual_crc, stored_crc.unwrap());
    }

    #[test]
    fn crc_detects_bitflip_in_file() {
        let original_data = b"test data for CRC";
        let crc = crc32::crc32(original_data);
        let mut file = make_azth_v3(original_data.len() as u32, 3, &[0x55; 10], crc);
        file[HEADER_SIZE] ^= 0x01;
        let (_, stored_crc) = extract_stream_and_crc(&file, 3);
        assert_eq!(stored_crc, Some(crc));
    }

    // --- Coder determinism ---

    #[test]
    fn coder_deterministic_output() {
        let n = 256;
        let mut probs = vec![0.001f32; n];
        probs[0] = 0.4;
        probs[1] = 0.3;
        probs[10] = 0.1;
        let sum: f32 = probs.iter().sum();
        for p in &mut probs { *p /= sum; }
        let cdf = Cdf::from_probs(&probs);
        let symbols: Vec<usize> = vec![0, 1, 0, 10, 255, 0, 0, 1, 128, 50];

        let encode_once = || {
            let mut enc = StreamEncoder::new(CoderKind::CURRENT);
            for &s in &symbols { enc.encode_symbol(s, &cdf); }
            enc.finish()
        };

        assert_eq!(encode_once(), encode_once());
    }

    // --- validate_u32_size (R-007) ---

    #[test]
    fn validate_u32_size_accepts_max() {
        let result = validate_u32_size(u32::MAX as usize, "test");
        assert_eq!(result.unwrap(), u32::MAX);
    }

    #[test]
    fn validate_u32_size_accepts_zero() {
        assert_eq!(validate_u32_size(0, "test").unwrap(), 0);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn validate_u32_size_rejects_overflow() {
        let too_big = u32::MAX as usize + 1;
        assert!(validate_u32_size(too_big, "TOTAL_BYTES").is_err());
    }

    #[test]
    fn cdf_from_logits_deterministic() {
        let logits: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.1).collect();
        let cdf1 = cdf_from_logits(&logits);
        let cdf2 = cdf_from_logits(&logits);
        assert_eq!(cdf1.total, cdf2.total);
        let mut enc1 = StreamEncoder::new(CoderKind::CURRENT);
        let mut enc2 = StreamEncoder::new(CoderKind::CURRENT);
        enc1.encode_symbol(42, &cdf1);
        enc2.encode_symbol(42, &cdf2);
        assert_eq!(enc1.finish(), enc2.finish());
    }

    // --- CoderMetrics (R-009) ---

    #[test]
    fn coder_metrics_perfect_efficiency() {
        // 100 bytes input, 80 bits theoretical, 80 bits actual (10 bytes)
        let m = CoderMetrics { input_bytes: 100, compressed_bytes: 10, ce_bits: 80.0 };
        assert!((m.ce_bpb() - 0.80).abs() < 1e-10);
        assert!((m.compressed_bpb() - 0.80).abs() < 1e-10);
        assert!(m.overhead_bpb().abs() < 1e-10);
        assert!((m.efficiency_pct() - 100.0).abs() < 1e-10);
        assert!((m.ratio() - 0.10).abs() < 1e-10);
    }

    #[test]
    fn coder_metrics_with_overhead() {
        // 1000 bytes input, 4000 bits entropy, 5000 bits actual (625 bytes)
        let m = CoderMetrics { input_bytes: 1000, compressed_bytes: 625, ce_bits: 4000.0 };
        assert!((m.ce_bpb() - 4.0).abs() < 1e-10);
        assert!((m.compressed_bpb() - 5.0).abs() < 1e-10);
        assert!((m.overhead_bpb() - 1.0).abs() < 1e-10);
        assert!((m.efficiency_pct() - 80.0).abs() < 1e-10);
    }

    #[test]
    fn coder_metrics_zero_input() {
        let m = CoderMetrics { input_bytes: 0, compressed_bytes: 0, ce_bits: 0.0 };
        assert_eq!(m.ce_bpb(), 0.0);
        assert_eq!(m.compressed_bpb(), 0.0);
        assert_eq!(m.efficiency_pct(), 0.0);
    }

    // --- emb-surgery header (R-010) ---

    #[test]
    fn parse_emb_surgery_str_variants() {
        assert_eq!(parse_emb_surgery_str(""), (EMB_METHOD_NONE, 0.0));
        assert_eq!(parse_emb_surgery_str("norm"), (EMB_METHOD_NORM, 0.0));
        assert_eq!(parse_emb_surgery_str("spread"), (EMB_METHOD_SPREAD, 0.0));
        let (m, a) = parse_emb_surgery_str("center0.3");
        assert_eq!(m, EMB_METHOD_CENTER);
        assert!((a - 0.3).abs() < 1e-6);
        let (m, a) = parse_emb_surgery_str("center");
        assert_eq!(m, EMB_METHOD_CENTER);
        assert!((a - 0.3).abs() < 1e-6); // default alpha
        let (m, a) = parse_emb_surgery_str("center0.5");
        assert_eq!(m, EMB_METHOD_CENTER);
        assert!((a - 0.5).abs() < 1e-6);
    }

    #[test]
    fn emb_surgery_roundtrip_string() {
        assert_eq!(emb_surgery_to_string(EMB_METHOD_NONE, 0.0), "");
        assert_eq!(emb_surgery_to_string(EMB_METHOD_NORM, 0.0), "norm");
        assert_eq!(emb_surgery_to_string(EMB_METHOD_SPREAD, 0.0), "spread");
        assert_eq!(emb_surgery_to_string(EMB_METHOD_CENTER, 0.3), "center0.3");
    }

    #[test]
    fn build_v4_header_with_emb_surgery() {
        let hdr = build_v4_header(1000, 0.30, 0.50, 0.01, "center0.3", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        // 13 base + 5 emb-surgery = 18 bytes
        assert_eq!(hdr.len(), V4_HEADER_BASE + EMB_SURGERY_BYTES);
        assert_eq!(hdr[12], V4_FLAG_EMB_SURGERY);
        assert_eq!(hdr[13], EMB_METHOD_CENTER);
        let alpha = f32::from_le_bytes([hdr[14], hdr[15], hdr[16], hdr[17]]);
        assert!((alpha - 0.3).abs() < 1e-6);
    }

    #[test]
    fn build_v4_header_custom_hp_plus_emb_surgery() {
        let hdr = build_v4_header(1000, 0.5, 0.7, 0.02, "norm", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        // 13 base + 12 custom HP + 5 emb-surgery = 30 bytes
        assert_eq!(hdr.len(), V4_HEADER_BASE + 12 + EMB_SURGERY_BYTES);
        assert_eq!(hdr[12], V4_FLAG_CUSTOM_HP | V4_FLAG_EMB_SURGERY);
        // HP at offset 13
        let lr = f32::from_le_bytes([hdr[13], hdr[14], hdr[15], hdr[16]]);
        assert!((lr - 0.5).abs() < 1e-6);
        // Emb-surgery at offset 25
        assert_eq!(hdr[25], EMB_METHOD_NORM);
    }

    #[test]
    fn parse_header_v4_emb_surgery() {
        let hdr = build_v4_header(500, 0.30, 0.50, 0.01, "center0.3", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        let mut file = Vec::new();
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&[0u8; 8]); // stream
        file.extend_from_slice(&0u32.to_le_bytes()); // crc
        let info = parse_header(&file).unwrap();
        assert_eq!(info.version, 4);
        assert_eq!(info.total_bytes, 500);
        assert_eq!(info.emb_surgery, "center0.3");
        assert_eq!(info.header_size, V4_HEADER_BASE + EMB_SURGERY_BYTES);
    }

    #[test]
    fn parse_header_v4_custom_hp_plus_emb_surgery() {
        let hdr = build_v4_header(999, 0.5, 0.7, 0.02, "spread", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        let mut file = Vec::new();
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&[0u8; 4]); // stream
        file.extend_from_slice(&0u32.to_le_bytes()); // crc
        let info = parse_header(&file).unwrap();
        assert_eq!(info.version, 4);
        assert_eq!(info.emb_surgery, "spread");
        assert!((info.bias_lr - 0.5).abs() < 1e-6);
        assert_eq!(info.header_size, V4_HEADER_BASE + 12 + EMB_SURGERY_BYTES);
    }

    #[test]
    fn parse_header_v4_no_emb_surgery() {
        let file = make_azth_v4_default(100, &[0u8; 8], 0);
        let info = parse_header(&file).unwrap();
        assert_eq!(info.emb_surgery, "");
    }

    #[test]
    fn v4_emb_surgery_flag_rejected_by_old_reserved_check() {
        // Verify that 0x02 flag alone is accepted (not rejected as "unknown")
        let hdr = build_v4_header(100, 0.30, 0.50, 0.01, "norm", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        let mut file = Vec::new();
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&[0u8; 8]);
        file.extend_from_slice(&0u32.to_le_bytes());
        assert!(parse_header(&file).is_ok());
    }

    #[test]
    fn parse_header_v4_enhanced_cm_with_emb() {
        // 0x80 (enhanced CM) + 0x02 (emb-surgery) are both known flags
        let mut hdr = build_v4_header(100, 0.30, 0.50, 0.01, "center0.3", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        hdr[12] |= V4_FLAG_ENHANCED_CM;
        let mut file = Vec::new();
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&[0u8; 8]);
        file.extend_from_slice(&0u32.to_le_bytes());
        let info = parse_header(&file).unwrap();
        assert!(info.enhanced_cm);
    }

    // --- R-039: backbone choice header tests ---

    #[test]
    fn backbone_choice_roundtrip() {
        assert_eq!(BackboneChoice::from_header_byte(0), Some(BackboneChoice::Rwkv));
        assert_eq!(BackboneChoice::from_header_byte(1), Some(BackboneChoice::Mamba));
        assert_eq!(BackboneChoice::from_header_byte(2), Some(BackboneChoice::MambaByte));
        assert_eq!(BackboneChoice::from_header_byte(3), Some(BackboneChoice::Plugin));
        assert_eq!(BackboneChoice::from_header_byte(4), None);
        assert_eq!(BackboneChoice::Rwkv.header_byte(), 0);
        assert_eq!(BackboneChoice::Mamba.header_byte(), 1);
        assert_eq!(BackboneChoice::MambaByte.header_byte(), 2);
        assert_eq!(BackboneChoice::Plugin.header_byte(), 3);
    }

    #[test]
    fn backbone_choice_from_str() {
        assert_eq!(BackboneChoice::from_str_opt("rwkv"), Some(BackboneChoice::Rwkv));
        assert_eq!(BackboneChoice::from_str_opt("mamba"), Some(BackboneChoice::Mamba));
        assert_eq!(BackboneChoice::from_str_opt("mambabyte"), Some(BackboneChoice::MambaByte));
        assert_eq!(BackboneChoice::from_str_opt("auto"), None);
        assert_eq!(BackboneChoice::from_str_opt(""), None);
    }

    #[test]
    fn build_v4_header_rwkv_no_backbone_flag() {
        let hdr = build_v4_header(1000, 0.30, 0.50, 0.01, "", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        assert_eq!(hdr.len(), V4_HEADER_BASE);
        assert_eq!(hdr[12] & V4_FLAG_BACKBONE, 0); // no backbone flag for RWKV default
    }

    #[test]
    fn build_v4_header_mamba_sets_backbone_flag() {
        let hdr = build_v4_header(1000, 0.30, 0.50, 0.01, "", false, 0, 0, 0, BackboneChoice::Mamba, false);
        assert_eq!(hdr.len(), V4_HEADER_BASE + 1); // +1 byte for backbone
        assert_ne!(hdr[12] & V4_FLAG_BACKBONE, 0);
        assert_eq!(hdr[V4_HEADER_BASE], 1); // Mamba = 1
    }

    #[test]
    fn parse_header_v4_mamba_backbone() {
        let hdr = build_v4_header(500, 0.30, 0.50, 0.01, "", false, 0, 0, 0, BackboneChoice::Mamba, false);
        let mut file = Vec::new();
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&[0u8; 8]); // stream
        file.extend_from_slice(&0u32.to_le_bytes()); // CRC
        let info = parse_header(&file).unwrap();
        assert_eq!(info.backbone, BackboneChoice::Mamba);
        assert_eq!(info.header_size, V4_HEADER_BASE + 1);
    }

    #[test]
    fn parse_header_v4_rwkv_default_backbone() {
        let hdr = build_v4_header(500, 0.30, 0.50, 0.01, "", false, 0, 0, 0, BackboneChoice::Rwkv, false);
        let mut file = Vec::new();
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&[0u8; 8]);
        file.extend_from_slice(&0u32.to_le_bytes());
        let info = parse_header(&file).unwrap();
        assert_eq!(info.backbone, BackboneChoice::Rwkv);
    }

    #[test]
    fn parse_header_v4_mamba_with_custom_hp() {
        let hdr = build_v4_header(500, 0.5, 0.7, 0.02, "", false, 0, 0, 0, BackboneChoice::Mamba, false);
        let mut file = Vec::new();
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&[0u8; 8]);
        file.extend_from_slice(&0u32.to_le_bytes());
        let info = parse_header(&file).unwrap();
        assert_eq!(info.backbone, BackboneChoice::Mamba);
        assert_eq!(info.bias_lr, 0.5);
    }

    #[test]
    fn route_backbone_most_to_mamba() {
        use crate::domain::content_detect::ContentType;
        use crate::domain::backbone::route_backbone;
        assert_eq!(route_backbone(&ContentType::Text), BackboneChoice::Mamba);
        assert_eq!(route_backbone(&ContentType::StructuredText), BackboneChoice::Mamba);
        assert_eq!(route_backbone(&ContentType::Executable), BackboneChoice::Mamba);
        assert_eq!(route_backbone(&ContentType::FloatArray), BackboneChoice::Mamba);
        assert_eq!(route_backbone(&ContentType::HighEntropy), BackboneChoice::Mamba);
    }

    #[test]
    fn route_backbone_always_mamba() {
        use crate::domain::content_detect::ContentType;
        use crate::domain::backbone::route_backbone;
        // Post-BUG-001: Mamba always (simplified routing)
        assert_eq!(route_backbone(&ContentType::GenericBinary), BackboneChoice::Mamba);
        assert_eq!(route_backbone(&ContentType::Text), BackboneChoice::Mamba);
    }

    // ---- R-099: RDKT v5 PROFILE byte ----

    /// Header with every optional v4 field present (Mamba backbone).
    fn all_fields_header(profile: WeightProfile) -> Vec<u8> {
        build_header(
            4321, 0.25, 0.6, 0.02, "center0.3", true, 4, 1, 50,
            BackboneChoice::Mamba, true, profile, 0,
        )
    }

    // ---- R-108: RESET_LOG2 field (PROFILE bit 6) ----

    #[test]
    fn reset_period_roundtrips_through_header() {
        let base = all_fields_header(WeightProfile::Q8);
        let with = build_header(
            4321, 0.25, 0.6, 0.02, "center0.3", true, 4, 1, 50,
            BackboneChoice::Mamba, true, WeightProfile::Q8, 12,
        );
        assert_eq!(with.len(), base.len() + 1);
        assert_eq!(with[13], 0x11 | V5_PROFILE_RESET_FLAG | V5_PROFILE_WIDE_CODER);
        assert_eq!(with[14], 12);
        assert_eq!(with[15..], base[14..]); // optional v4 fields shifted by one more byte
        let hdr = parse_header(&with_payload(&with)).unwrap();
        assert_eq!((hdr.reset_log2, hdr.reset_every()), (12, 4096));
        assert_eq!(hdr.header_size, with.len());
        assert_eq!((hdr.profile, hdr.numeric_contract), (WeightProfile::Q8, NumericContract::FmathV1));
        let none = parse_header(&with_payload(&base)).unwrap();
        assert_eq!((none.reset_log2, none.reset_every()), (0, 0));
    }

    #[test]
    fn reset_log2_out_of_range_or_truncated_is_rejected() {
        for bad in [0u8, 7, 21, 255] {
            let mut h = build_header(10, 0.30, 0.5, 0.01, "", false, 0, 0, 0, BackboneChoice::Mamba, true,
                                     WeightProfile::F32, 12);
            h[14] = bad;
            let err = parse_header(&with_payload(&h)).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(err.contains("RESET_LOG2"), "{}: {}", bad, err);
        }
        // Flag set but the byte is missing: the header itself is the whole file.
        let mut h = build_header(10, 0.30, 0.5, 0.01, "", false, 0, 0, 0, BackboneChoice::Rwkv, true,
                                 WeightProfile::F32, 0);
        h[13] |= V5_PROFILE_RESET_FLAG;
        let err = parse_header(&h).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(err.contains("truncated"), "{}", err);
    }

    #[test]
    fn reset_every_cli_parsing_and_defaults() {
        assert_eq!(parse_reset_every("0").unwrap(), 0);
        assert_eq!(parse_reset_every("4096").unwrap(), 12);
        assert_eq!(parse_reset_every("256").unwrap(), 8);
        assert_eq!(parse_reset_every("1048576").unwrap(), 20);
        for bad in ["3000", "128", "2097152", "abc", "-1"] {
            assert!(parse_reset_every(bad).is_err(), "{}", bad);
        }
        assert_eq!(default_reset_log2(BackboneChoice::Mamba), DEFAULT_RESET_LOG2);
        assert_eq!(default_reset_log2(BackboneChoice::MambaByte), DEFAULT_RESET_LOG2);
        assert_eq!(default_reset_log2(BackboneChoice::Rwkv), 0);
        assert_eq!(default_reset_log2(BackboneChoice::Plugin), DEFAULT_RESET_LOG2); // GPU plugin hosts Mamba-130M
        assert_eq!(resolve_reset_log2("", BackboneChoice::Mamba).unwrap(), DEFAULT_RESET_LOG2);
        assert_eq!(resolve_reset_log2("0", BackboneChoice::Mamba).unwrap(), 0);
        assert_eq!(resolve_reset_log2("8192", BackboneChoice::Rwkv).unwrap(), 0); // ignored with a warning
        assert_eq!(reset_every_from_log2(0), 0);
        assert_eq!(reset_every_from_log2(13), 8192);
    }

    fn with_payload(hdr: &[u8]) -> Vec<u8> {
        let mut file = hdr.to_vec();
        file.extend_from_slice(&[0xAB; 16]);
        file.extend_from_slice(&0xDEADBEEFu32.to_le_bytes());
        file
    }

    fn all_fields_v4_header() -> Vec<u8> {
        build_v4_header(4321, 0.25, 0.6, 0.02, "center0.3", true, 4, 1, 50, BackboneChoice::Mamba, true)
    }

    #[test]
    fn build_header_is_v4_plus_profile_byte_for_every_profile() {
        // R-104: the encoder always writes v5 (PROFILE carries the numeric contract).
        let v4 = all_fields_v4_header();
        assert_eq!(&v4[..8], MAGIC_V4);
        for (profile, byte) in [(WeightProfile::F32, 0x90u8), (WeightProfile::Q8, 0x91)] {
            let v5 = all_fields_header(profile);
            assert_eq!(&v5[..8], MAGIC_V5);
            assert_eq!(v5.len(), v4.len() + 1);
            assert_eq!(v5[8..13], v4[8..13]); // TOTAL_BYTES + FLAGS unchanged
            assert_eq!(v5[13], byte); // PROFILE: quant | contract 1 (fmath-v1) << 4 | WIDE_CODER (R-124)
            assert_eq!(v5[14..], v4[13..]); // optional fields shifted by one byte
        }
    }

    #[test]
    fn numeric_contract_from_header() {
        // v5 written now -> fmath-v1; v4 and v5 with contract bits 0 -> legacy libm.
        let cur = parse_header(&with_payload(&all_fields_header(WeightProfile::F32))).unwrap();
        assert_eq!(cur.numeric_contract, NumericContract::FmathV1);
        assert_eq!(cur.numeric_contract, NumericContract::CURRENT);
        let v4 = parse_header(&with_payload(&all_fields_v4_header())).unwrap();
        assert_eq!((v4.version, v4.numeric_contract), (4, NumericContract::LegacyLibm));
        let mut r099 = all_fields_header(WeightProfile::Q8);
        r099[13] = 0x01; // pre-R-104 v5 (R-099): Q8, contract 0
        let old = parse_header(&with_payload(&r099)).unwrap();
        assert_eq!((old.profile, old.numeric_contract), (WeightProfile::Q8, NumericContract::LegacyLibm));
    }

    #[test]
    fn unknown_numeric_contract_fails_while_parsing() {
        for byte in [0x31u8, 0x30] {
            let mut hdr = all_fields_header(WeightProfile::Q8);
            hdr[13] = byte;
            let err = parse_header(&with_payload(&hdr)).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(err.contains("numeric contract"), "0x{:02X}: {}", byte, err);
        }
    }

    /// R-107: contract 2 (fma-v1) is written for Mamba and parsed back; it is
    /// rejected for RWKV both when writing and when parsing.
    #[test]
    fn fma_contract_header_write_parse_and_backbone_check() {
        let fma = NumericContract::FmaV1;
        for (profile, byte) in [(WeightProfile::F32, 0x20u8), (WeightProfile::Q8, 0x21)] {
            assert_eq!(profile_byte(profile, fma), byte);
            assert_eq!(parse_profile_byte(byte).unwrap(), (profile, fma));
            for backbone in [BackboneChoice::Mamba, BackboneChoice::MambaByte] {
                let hdr = build_header_with(4321, 0.25, 0.6, 0.02, "center0.3", true, 4, 1, 50,
                    backbone, true, profile, fma, 0).unwrap();
                let plain = build_header_with(4321, 0.25, 0.6, 0.02, "center0.3", true, 4, 1, 50,
                    backbone, true, profile, NumericContract::CURRENT, 0).unwrap();
                assert_eq!(hdr[13], byte | V5_PROFILE_WIDE_CODER);
                assert_eq!((&hdr[..13], &hdr[14..]), (&plain[..13], &plain[14..])); // only PROFILE differs
                let info = parse_header(&with_payload(&hdr)).unwrap();
                assert_eq!((info.profile, info.numeric_contract), (profile, fma));
            }
        }
        let rwkv = build_header_with(10, 0.30, 0.50, 0.01, "", false, 0, 0, 0,
            BackboneChoice::Rwkv, true, WeightProfile::F32, fma, 0);
        assert!(rwkv.unwrap_err().to_string().contains("Mamba family"));
        // Hand-crafted RWKV + contract 2 fails while parsing.
        let mut file = with_payload(&build_header(10, 0.30, 0.50, 0.01, "", false, 0, 0, 0,
            BackboneChoice::Rwkv, true, WeightProfile::F32, 0));
        file[V4_HEADER_BASE] = 0x20;
        let err = parse_header(&file).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(err.contains("Mamba family"), "{}", err);
        // The default writer contract is unchanged (contract 1).
        assert_eq!(all_fields_header(WeightProfile::Q8)[13], 0x11 | V5_PROFILE_WIDE_CODER);
    }

    #[test]
    fn numeric_flag_parsing() {
        for s in ["", "auto", "fmath", "FMATH", "fmath-v1", "1"] {
            assert_eq!(parse_numeric_flag(s).unwrap(), NumericContract::FmathV1, "{}", s);
        }
        for s in ["fma", "FMA", "fma-v1", "2"] {
            assert_eq!(parse_numeric_flag(s).unwrap(), NumericContract::FmaV1, "{}", s);
        }
        for s in ["0", "3", "legacy", "fmadd"] {
            assert!(parse_numeric_flag(s).is_err(), "{}", s);
        }
    }

    /// A misspelled value of an enumerated flag is an error that lists the valid values;
    /// it never selects the default silently (`--backbone rwkvv` used to mean Mamba, an
    /// unknown `--quant` meant "auto" for RWKV, an unknown `--e8e9/--shuffle/--delta` "auto").
    #[test]
    fn enumerated_flags_reject_misspelled_values() {
        use crate::domain::quant::QuantLevel;
        for auto in ["", "auto", "AUTO"] {
            assert_eq!(parse_backbone_flag(auto).unwrap(), None, "{:?}", auto);
            assert!(parse_quant_override(auto).unwrap().is_none(), "{:?}", auto);
        }
        let names = [("rwkv", BackboneChoice::Rwkv), ("Mamba", BackboneChoice::Mamba),
                     ("mambabyte", BackboneChoice::MambaByte), ("PLUGIN", BackboneChoice::Plugin)];
        for (name, choice) in names {
            assert_eq!(parse_backbone_flag(name).unwrap(), Some(choice), "{}", name);
        }
        for bad in ["rwkvv", "mamba ", "mamba,rwkv", "gpt", "0"] {
            let err = parse_backbone_flag(bad).unwrap_err().to_string();
            assert!(err.contains("--backbone") && err.contains(bad), "{}", err);
            assert!(err.contains("rwkv, mamba, mambabyte, plugin, auto"), "{}", err);
        }

        let level = |s: &str| match parse_quant_override(s) {
            Ok(Some(QuantPolicy::Uniform(l))) => Some(l),
            _ => None,
        };
        assert_eq!(level("f32"), Some(QuantLevel::F32));
        assert_eq!(level("Q8"), Some(QuantLevel::Q8));
        assert_eq!(level("q4"), Some(QuantLevel::Q4 { group_size: 64 }));
        for bad in ["q88", "q6", "f16", "int8", "on"] {
            let err = parse_quant_override(bad).unwrap_err().to_string();
            assert!(err.contains("--quant") && err.contains(bad), "{}", err);
            assert!(err.contains("f32, q8, q4, auto"), "{}", err);
        }

        for ok in ["", "auto", "on", "off"] {
            for flag in ["--e8e9", "--shuffle", "--delta"] {
                assert!(check_mode_flag(flag, ok, flag != "--e8e9").is_ok(), "{} {:?}", flag, ok);
            }
        }
        for ok in ["on:4", "on:1", "on:0", "on:255"] {
            assert!(check_mode_flag("--shuffle", ok, true).is_ok(), "{}", ok);
            assert!(check_mode_flag("--e8e9", ok, false).is_err(), "--e8e9 takes no stride: {}", ok);
        }
        for bad in ["ON", "yes", "onn", "on:", "on:abc", "on:256", "4", "of"] {
            let err = check_mode_flag("--delta", bad, true).unwrap_err().to_string();
            assert!(err.contains("--delta") && err.contains("auto, on, on:N"), "{}", err);
        }
    }

    #[test]
    fn cdf_contracts_default_and_agreement() {
        let logits: Vec<f32> = (0..4096).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.37).collect();
        let cur = cdf_from_logits(&logits);
        let fm = cdf_from_logits_with(&logits, NumericContract::FmathV1, CoderKind::CURRENT);
        let leg = cdf_from_logits_with(&logits, NumericContract::LegacyLibm, CoderKind::CURRENT);
        assert_eq!(cur.total, leg.total);
        for sym in 0..logits.len() {
            assert_eq!(cur.range(sym), fm.range(sym)); // default = CURRENT = fmath-v1
            // libm vs fmath differ by <= 1 ulp f64 per exp: frequencies agree to +-2.
            let (fl, fh) = fm.range(sym);
            let (ll, lh) = leg.range(sym);
            assert!((fh - fl).abs_diff(lh - ll) <= 2, "sym {}", sym);
        }
    }

    #[test]
    fn parse_header_v5_roundtrip_all_fields() {
        let hdr = all_fields_header(WeightProfile::Q8);
        let file = with_payload(&hdr);
        assert_eq!(validate_magic(&file).unwrap(), 5);
        let info = parse_header(&file).unwrap();
        let v4 = parse_header(&with_payload(&all_fields_v4_header())).unwrap();
        assert_eq!(info.version, 5);
        assert_eq!(info.profile, WeightProfile::Q8);
        assert_eq!(v4.profile, WeightProfile::F32);
        assert_eq!(info.header_size, hdr.len());
        assert_eq!(info.header_size, v4.header_size + 1);
        assert_eq!(info.total_bytes, 4321);
        assert_eq!((info.bias_lr, info.ngram_scale, info.mix_eta), (0.25, 0.6, 0.02));
        assert_eq!(info.emb_surgery, v4.emb_surgery);
        assert!(info.e8e9 && info.enhanced_cm);
        assert_eq!((info.shuffle_stride, info.delta_stride, info.skip_threshold), (4, 1, 50));
        assert_eq!(info.backbone, BackboneChoice::Mamba);
        let (stream, crc) = extract_stream_and_crc_v(&file, info.header_size, info.version).unwrap();
        assert_eq!(stream, &[0xAB; 16]);
        assert_eq!(crc, Some(0xDEADBEEF));
    }

    #[test]
    fn parse_header_v5_minimal() {
        let hdr = build_header(10, 0.30, 0.50, 0.01, "", false, 0, 0, 0, BackboneChoice::Mamba, false,
            WeightProfile::Q8, 0);
        assert_eq!(hdr.len(), V5_HEADER_BASE + 1); // + backbone byte
        let info = parse_header(&with_payload(&hdr)).unwrap();
        assert_eq!(info.profile, WeightProfile::Q8);
        assert_eq!(info.backbone, BackboneChoice::Mamba);
    }

    #[test]
    fn validate_magic_v5_min_size() {
        let mut data = vec![0u8; V5_HEADER_BASE];
        data[..8].copy_from_slice(MAGIC_V5);
        assert_eq!(validate_magic(&data).unwrap(), 5);
        assert!(validate_magic(&data[..V5_HEADER_BASE - 1]).is_err());
    }

    #[test]
    fn parse_profile_byte_rejects_reserved() {
        let (leg, fm) = (NumericContract::LegacyLibm, NumericContract::FmathV1);
        assert_eq!(parse_profile_byte(0).unwrap(), (WeightProfile::F32, leg));
        assert_eq!(parse_profile_byte(1).unwrap(), (WeightProfile::Q8, leg));
        assert_eq!(parse_profile_byte(0x10).unwrap(), (WeightProfile::F32, fm));
        assert_eq!(parse_profile_byte(0x11).unwrap(), (WeightProfile::Q8, fm));
        assert_eq!(profile_byte(WeightProfile::Q8, fm), 0x11);
        let q6 = parse_profile_byte(V5_PROFILE_QUANT_Q6_RESERVED).unwrap_err().to_string();
        assert!(q6.contains("Q6"), "{}", q6);
        assert!(parse_profile_byte(7).is_err());
        assert!(parse_profile_byte(0x22).is_err()); // contract 2 with reserved quant Q6
        assert!(parse_profile_byte(0x30).is_err()); // contract 3 (reserved)
        assert_eq!(parse_profile_byte(0x51).unwrap(), (WeightProfile::Q8, fm)); // bit 6 = RESET flag (R-108)
        assert_eq!(parse_profile_byte(0x91).unwrap(), (WeightProfile::Q8, fm)); // bit 7 = WIDE_CODER (R-124)
    }

    // ---- R-124: coder declared in the header (PROFILE bit 7) ----

    #[test]
    fn coder_kind_comes_from_the_header() {
        // The encoder always declares the 64-bit coder.
        let new = all_fields_header(WeightProfile::Q8);
        assert_eq!(parse_header(&with_payload(&new)).unwrap().coder, CoderKind::Range64);
        // The same header without bit 7 is a pre-R-124 archive: 32-bit coder, same layout.
        let mut old = new.clone();
        old[13] &= !V5_PROFILE_WIDE_CODER;
        let info = parse_header(&with_payload(&old)).unwrap();
        assert_eq!((info.coder, info.header_size), (CoderKind::Range32, new.len()));
        // v4 and the legacy magic never carry it.
        let v4 = parse_header(&with_payload(&all_fields_v4_header())).unwrap();
        assert_eq!(v4.coder, CoderKind::Range32);
        assert_eq!((CoderKind::Range32.cdf_total(), CoderKind::Range64.cdf_total()), (1 << 24, 1 << 28));
        // `--coder 32` writes exactly that pre-R-124 header.
        let mut redeclared = new.clone();
        declare_coder(&mut redeclared, CoderKind::Range32);
        assert_eq!(redeclared, old);
        declare_coder(&mut redeclared, CoderKind::Range64);
        assert_eq!(redeclared, new);
        assert_eq!(parse_coder_flag("").unwrap(), CoderKind::CURRENT);
        assert_eq!(parse_coder_flag("64").unwrap(), CoderKind::Range64);
        assert_eq!(parse_coder_flag("32").unwrap(), CoderKind::Range32);
        assert!(parse_coder_flag("16").is_err());
    }

    #[test]
    fn both_coders_roundtrip_through_the_stream_wrappers() {
        let logits = |t: usize| -> Vec<f32> {
            (0..1500).map(|i| (((i * 31 + t * 17) % 257) as f32 - 128.0) * 0.21).collect()
        };
        // Mostly the most likely symbol, as in a predicted stream; every 9th one is arbitrary
        // (a mispredicted token costs up to 28 bits with the 2^28 total, 24 with 2^24).
        let argmax = |l: &[f32]| (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b });
        let symbols: Vec<usize> = (0..400)
            .map(|t| if t % 9 == 8 { (t * 97 + t / 5) % 1500 } else { argmax(&logits(t)) })
            .collect();
        let contract = NumericContract::CURRENT;
        for kind in [CoderKind::Range32, CoderKind::Range64] {
            let mut enc = StreamEncoder::new(kind);
            enc.encode_symbol(symbols[0], &Cdf::uniform(1500));
            for t in 1..symbols.len() {
                enc.encode_symbol(symbols[t], &cdf_from_logits_with(&logits(t), contract, kind));
            }
            let stream = enc.finish();
            let mut dec = StreamDecoder::new(kind, &stream);
            let mut out = vec![decode_checked(&mut dec, &Cdf::uniform(1500), 1500, 0).unwrap() as usize];
            for t in 1..symbols.len() {
                let cdf = cdf_from_logits_with(&logits(t), contract, kind);
                out.push(decode_checked(&mut dec, &cdf, 1500, t).unwrap() as usize);
            }
            assert_eq!(out, symbols, "{}", kind);
            // The owned decoder (lockstep slots) follows the same transitions.
            let mut owned = StreamDecoder::new_owned(kind, stream.clone());
            assert_eq!(owned.decode_symbol_checked(&Cdf::uniform(1500), 1500).unwrap(), symbols[0]);
        }
    }

    #[test]
    fn parse_header_v5_rejects_bad_profile() {
        let mut hdr = all_fields_header(WeightProfile::Q8);
        hdr[13] = 0x31;
        assert!(parse_header(&with_payload(&hdr)).is_err());
        hdr[13] = V5_PROFILE_QUANT_Q6_RESERVED;
        assert!(parse_header(&with_payload(&hdr)).is_err());
    }

    fn header_info(profile: WeightProfile, backbone: BackboneChoice) -> HeaderInfo {
        let hdr = build_header(10, 0.30, 0.50, 0.01, "", false, 0, 0, 0, backbone, true, profile, 0);
        let mut file = with_payload(&hdr);
        // RWKV+Q8 can't be produced by build_header users; craft it by hand.
        if backbone == BackboneChoice::Rwkv && profile != WeightProfile::F32 {
            file[V4_HEADER_BASE] = profile_byte(profile, NumericContract::CURRENT);
        }
        parse_header(&file).unwrap()
    }

    #[test]
    fn decompress_profile_comes_from_header() {
        let q8 = header_info(WeightProfile::Q8, BackboneChoice::Mamba);
        for cli in ["", "auto", "q8", "Q8"] {
            assert_eq!(resolve_decompress_profile(cli, &q8).unwrap(), WeightProfile::Q8, "{}", cli);
        }
        let f32h = header_info(WeightProfile::F32, BackboneChoice::Mamba);
        assert_eq!(resolve_decompress_profile("", &f32h).unwrap(), WeightProfile::F32);
    }

    #[test]
    fn decompress_rejects_conflicting_quant_before_decoding() {
        let q8 = header_info(WeightProfile::Q8, BackboneChoice::Mamba);
        let err = resolve_decompress_profile("f32", &q8).unwrap_err().to_string();
        assert!(err.contains("weight profile mismatch") && err.contains("Q8"), "{}", err);
        let f32h = header_info(WeightProfile::F32, BackboneChoice::Mamba);
        assert!(resolve_decompress_profile("q8", &f32h).is_err());
        assert!(resolve_decompress_profile("q4", &f32h).is_err());
        let rwkv_q8 = header_info(WeightProfile::Q8, BackboneChoice::Rwkv);
        assert!(resolve_decompress_profile("", &rwkv_q8).is_err());
    }

    #[test]
    fn compress_profile_resolution() {
        let m = BackboneChoice::Mamba;
        assert_eq!(resolve_compress_profile("q8", m).unwrap(), WeightProfile::Q8);
        assert_eq!(resolve_compress_profile("f32", m).unwrap(), WeightProfile::F32);
        assert_eq!(resolve_compress_profile("", m).unwrap(), model_loader::AUTO_MAMBA_PROFILE);
        assert_eq!(resolve_compress_profile("auto", m).unwrap(), model_loader::AUTO_MAMBA_PROFILE);
        assert_eq!(resolve_compress_profile("q8", BackboneChoice::MambaByte).unwrap(), WeightProfile::Q8);
        assert!(resolve_compress_profile("q4", m).is_err());
        // RWKV keeps its own quantization path; never recorded as a profile.
        assert_eq!(resolve_compress_profile("q8", BackboneChoice::Rwkv).unwrap(), WeightProfile::F32);
    }

    /// Toy Q8 "model": logits = E_q8 · dequant(E_q8[prev_token]) through the
    /// pooled Q8 GEMV — exercises quantize → pooled kernel → CDF → coder →
    /// v5 container → parse → decode, without real weights. R-107: for both
    /// numeric contracts; the decoder picks the kernel from the header.
    #[test]
    fn q8_small_roundtrip_through_v5_container() {
        for contract in [NumericContract::FmathV1, NumericContract::FmaV1] {
            q8_small_roundtrip(contract);
        }
    }

    fn q8_small_roundtrip(contract: NumericContract) {
        use crate::domain::gemv::{gemv_q8w_into, Kernel, Q8wMatrix};
        use crate::domain::tensor::Tensor;
        let (vocab, d) = (96usize, 64usize);
        let mut seed = 12345u32;
        let data: Vec<f32> = (0..vocab * d).map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        }).collect();
        let emb = Q8wMatrix::quantize(&Tensor::from_data(data, vec![vocab, d]), 64);
        let logits_after = |tok: usize, k: Kernel| {
            let mut h = vec![0.0f32; d];
            emb.dequant_row_into(&mut h, tok);
            let mut l = vec![0.0f32; vocab];
            gemv_q8w_into(&mut l, &emb, &h, k);
            l
        };
        let enc_kernel = Kernel::for_contract(contract);
        let tokens: Vec<usize> = (0..200).map(|i| (i * 7 + i / 3) % vocab).collect();

        let mut enc = StreamEncoder::new(CoderKind::CURRENT);
        enc.encode_symbol(tokens[0], &Cdf::uniform(vocab));
        for t in 1..tokens.len() {
            enc.encode_symbol(tokens[t], &cdf_from_logits(&logits_after(tokens[t - 1], enc_kernel)));
        }
        let stream = enc.finish();
        let payload: Vec<u8> = tokens.iter().map(|&t| t as u8).collect();
        let hdr = build_header_with(payload.len() as u32, 0.30, 0.50, 0.01, "", false, 0, 0, 0,
            BackboneChoice::Mamba, true, WeightProfile::Q8, contract, 0).unwrap();
        let mut file = hdr.clone();
        file.extend_from_slice(&stream);
        file.extend_from_slice(&crc32::crc32(&payload).to_le_bytes());

        assert_eq!(validate_magic(&file).unwrap(), 5);
        let info = parse_header(&file).unwrap();
        assert_eq!(resolve_decompress_profile("", &info).unwrap(), WeightProfile::Q8);
        assert_eq!(info.numeric_contract, contract);
        let dec_kernel = Kernel::for_contract(info.numeric_contract);
        let (s, crc) = extract_stream_and_crc_v(&file, info.header_size, info.version).unwrap();
        assert_eq!(info.coder, CoderKind::CURRENT);
        let mut dec = StreamDecoder::new(info.coder, s);
        let mut out = vec![decode_checked(&mut dec, &Cdf::uniform(vocab), vocab, 0).unwrap() as usize];
        for t in 1..tokens.len() {
            let cdf = cdf_from_logits_with(&logits_after(out[t - 1], dec_kernel), info.numeric_contract, info.coder);
            out.push(decode_checked(&mut dec, &cdf, vocab, t).unwrap() as usize);
        }
        assert_eq!(out, tokens);
        let restored: Vec<u8> = out.iter().map(|&t| t as u8).collect();
        assert_eq!(Some(crc32::crc32(&restored)), crc);
    }

    /// R-118 micro-benchmark of the host probability kernels on one 50,280-entry step
    /// (`cargo test --release host_kernel_timing -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn host_kernel_timing() {
        use std::time::Instant;
        let n = 50_280;
        let mut seed = 0x1234_5678_9abc_def1u64;
        let logits: Vec<f32> = (0..n).map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            -25.0 * ((seed >> 11) as f64 / (1u64 << 53) as f64) as f32
        }).collect();
        let reps = 400;
        let per = |t: Instant| t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let mut sink = 0u64;
        let t = Instant::now();
        for _ in 0..reps {
            let m = logits.iter().copied().fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
            sink = sink.wrapping_add(m.to_bits());
        }
        eprintln!("max fold f64      {:.4} ms", per(t));
        let mut exps = vec![0.0f64; n];
        let t = Instant::now();
        for _ in 0..reps {
            NumericContract::FmathV1.exp_shifted_into(&logits, 0.0, &mut exps);
        }
        eprintln!("exp f64 slice     {:.4} ms", per(t));
        let t = Instant::now();
        for _ in 0..reps {
            for (o, &l) in exps.iter_mut().zip(&logits) {
                *o = NumericContract::FmathV1.exp(l as f64);
            }
        }
        eprintln!("exp f64 scalar    {:.4} ms", per(t));
        let t = Instant::now();
        let mut sum = 0.0f64;
        for _ in 0..reps {
            sum = 0.0;
            for &e in exps.iter() {
                sum += e;
            }
            sink = sink.wrapping_add(sum.to_bits());
        }
        eprintln!("sum f64           {:.4} ms", per(t));
        let t = Instant::now();
        for _ in 0..reps {
            let cdf = Cdf::from_exps_total(&exps, sum, CoderKind::CURRENT.cdf_total());
            sink = sink.wrapping_add(cdf.range(7).1 as u64);
        }
        eprintln!("from_exps_total   {:.4} ms", per(t));
        let t = Instant::now();
        for _ in 0..reps {
            let cdf = cdf_from_logits(&logits);
            sink = sink.wrapping_add(cdf.range(7).1 as u64);
        }
        eprintln!("cdf_from_logits   {:.4} ms", per(t));
        let mut probs = vec![0.0f32; n];
        let t = Instant::now();
        for _ in 0..reps {
            softmax_into(&logits, &mut probs);
        }
        eprintln!("softmax_into      {:.4} ms", per(t));
        eprintln!("sink {}", sink);
    }
}
