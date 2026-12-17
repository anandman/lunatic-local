//! Cohere Transcribe 2.0 (`cohere_asr_v2`, both Nano 0.45B and Full 2.15B) config and tokenizer.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct CohereAsrConfig {
    pub enc_layers: usize,
    pub enc_dim: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub enc_inter: usize,
    pub enc_conv_kernel: usize,
    pub enc_ff_scale: f32,
    pub enc_rms_eps: f32,
    pub enc_rope_theta: f32,
    pub enc_sub_channels: usize,
    pub enc_sub_factor: usize,
    pub num_mel_bins: usize,

    pub dec_layers: usize,
    pub dec_dim: usize,
    pub dec_heads: usize,
    pub dec_kv_heads: usize,
    pub dec_head_dim: usize,
    pub dec_inter: usize,
    pub dec_rms_eps: f32,
    pub dec_rope_theta: f32,
    pub dec_max_pos: usize,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub decoder_start_token_id: u32,
}

impl CohereAsrConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: serde_json::Value = serde_json::from_str(&txt).context("parse config.json")?;
        let mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        if mt != "cohere_asr_v2" {
            bail!("expected model_type=\"cohere_asr_v2\", got \"{mt}\"");
        }
        let enc = root.get("encoder_config").context("missing encoder_config")?;
        let dec = root.get("decoder_config").context("missing decoder_config")?;

        let u = |v: &serde_json::Value, k: &str, def: usize| {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def)
        };
        let f = |v: &serde_json::Value, k: &str, def: f32| {
            v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(def)
        };
        let rope_theta = |v: &serde_json::Value| {
            v.get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(10_000.0)
        };

        let enc_dim = u(enc, "hidden_size", 768);
        let enc_heads = u(enc, "num_attention_heads", 8);
        let enc_head_dim = u(enc, "head_dim", enc_dim / enc_heads);

        let dec_dim = u(dec, "hidden_size", 1024);
        let dec_heads = u(dec, "num_attention_heads", 8);
        let dec_kv_heads = u(dec, "num_key_value_heads", 4);
        let dec_head_dim = u(dec, "head_dim", dec_dim / dec_heads);

        Ok(Self {
            enc_layers: u(enc, "num_hidden_layers", 24),
            enc_dim,
            enc_heads,
            enc_head_dim,
            enc_inter: u(enc, "intermediate_size", enc_dim * 3),
            enc_conv_kernel: u(enc, "conv_kernel_size", 9),
            enc_ff_scale: f(enc, "feed_forward_residual_scale", 0.5),
            enc_rms_eps: f(enc, "rms_norm_eps", 2.44140625e-10),
            enc_rope_theta: rope_theta(enc),
            enc_sub_channels: u(enc, "subsampling_conv_channels", 256),
            enc_sub_factor: u(enc, "subsampling_factor", 8),
            num_mel_bins: u(enc, "num_mel_bins", 128),

            dec_layers: u(dec, "num_hidden_layers", 4),
            dec_dim,
            dec_heads,
            dec_kv_heads,
            dec_head_dim,
            dec_inter: u(dec, "intermediate_size", 3072),
            dec_rms_eps: f(dec, "rms_norm_eps", 2.44140625e-10),
            dec_rope_theta: rope_theta(dec),
            dec_max_pos: u(dec, "max_position_embeddings", 4096),
            vocab_size: u(dec, "vocab_size", u(&root, "vocab_size", 16_384)),
            eos_token_id: u(&root, "eos_token_id", 3) as u32,
            bos_token_id: u(&root, "bos_token_id", 4) as u32,
            decoder_start_token_id: u(&root, "decoder_start_token_id", 13_764) as u32,
        })
    }

    /// Output frame count after 3 stride-2 3x3 (pad=1) Conv2D subsampling layers.
    pub fn subsampled_len(&self, mel_frames: usize) -> usize {
        let mut t = mel_frames;
        let n_down = self.enc_sub_factor.trailing_zeros();
        for _ in 0..n_down {
            // floor((t + 2*1 - 3) / 2) + 1 = (t - 1) / 2 + 1 = (t + 1) / 2
            t = (t + 1) / 2;
        }
        t
    }
}

/// Minimal HuggingFace `tokenizer.json` decoder + prompt builder for Cohere Transcribe 2.0.
pub struct CohereAsrTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: std::collections::HashSet<u32>,
}

impl CohereAsrTokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("tokenizer.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: serde_json::Value = serde_json::from_str(&txt).context("parse tokenizer.json")?;
        let vocab_obj = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .context("tokenizer.json missing model.vocab object")?;

        let mut max_id = vocab_obj.len();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for a in added {
                if let Some(id) = a.get("id").and_then(|x| x.as_u64()) {
                    max_id = max_id.max(id as usize + 1);
                }
            }
        }
        let mut id_to_piece = vec![String::new(); max_id];
        let mut piece_to_id = HashMap::with_capacity(max_id);
        let mut special_ids = std::collections::HashSet::new();

        for (piece, id_v) in vocab_obj {
            if let Some(id) = id_v.as_u64() {
                let id_u = id as usize;
                if id_u < id_to_piece.len() {
                    id_to_piece[id_u] = piece.clone();
                }
                piece_to_id.insert(piece.clone(), id as u32);
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for a in added {
                if let (Some(id), Some(content)) = (
                    a.get("id").and_then(|x| x.as_u64()),
                    a.get("content").and_then(|x| x.as_str()),
                ) {
                    let id_u = id as usize;
                    if id_u < id_to_piece.len() {
                        id_to_piece[id_u] = content.to_string();
                    }
                    piece_to_id.insert(content.to_string(), id as u32);
                    if a.get("special").and_then(|x| x.as_bool()).unwrap_or(false) {
                        special_ids.insert(id as u32);
                    }
                }
            }
        }
        Ok(Self { id_to_piece, piece_to_id, special_ids })
    }

    pub fn token_id(&self, piece: &str) -> Result<u32> {
        self.piece_to_id
            .get(piece)
            .copied()
            .with_context(|| format!("unknown Cohere ASR token '{piece}'"))
    }

    /// Build the 6-token prompt: `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`,
    /// `<|{mode}|>`, `<|{lang}|>`. Pass `lang = None` for automatic language (`<|unklang|>`).
    pub fn build_prompt(&self, lang: Option<&str>, mode: &str, pnc: bool) -> Result<Vec<u32>> {
        let lang_tok = match lang {
            Some(l) if !l.is_empty() && l != "auto" => format!("<|{l}|>"),
            _ => "<|unklang|>".to_string(),
        };
        let mode_tok = format!("<|{mode}|>");
        let pnc_tok = if pnc { "<|pnc|>" } else { "<|nopnc|>" };
        Ok(vec![
            self.token_id("▁")?,
            self.token_id("<|startofcontext|>")?,
            self.token_id("<|startoftranscript|>")?,
            self.token_id(pnc_tok)?,
            self.token_id(&mode_tok)?,
            self.token_id(&lang_tok)?,
        ])
    }

    /// Decode generated token IDs (skipping special tokens, applying SentencePiece `▁` -> space + `<0xXX>` byte fallback).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            for ch in piece.chars() {
                if ch == '▁' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        let s = String::from_utf8_lossy(&bytes);
        s.strip_prefix(' ').unwrap_or(&s).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsampled_len_matches_three_stride2_convs() {
        let cfg = CohereAsrConfig {
            enc_layers: 24, enc_dim: 768, enc_heads: 8, enc_head_dim: 96, enc_inter: 2304,
            enc_conv_kernel: 9, enc_ff_scale: 0.5, enc_rms_eps: 2.44140625e-10, enc_rope_theta: 10_000.0,
            enc_sub_channels: 256, enc_sub_factor: 8, num_mel_bins: 128,
            dec_layers: 4, dec_dim: 1024, dec_heads: 8, dec_kv_heads: 4, dec_head_dim: 128,
            dec_inter: 3072, dec_rms_eps: 2.44140625e-10, dec_rope_theta: 10_000.0, dec_max_pos: 4096,
            vocab_size: 16384, eos_token_id: 3, bos_token_id: 4, decoder_start_token_id: 13764,
        };
        assert_eq!(cfg.subsampled_len(1002), 126);
        assert_eq!(cfg.subsampled_len(2568), 321);
        assert_eq!(cfg.subsampled_len(3500), 438);
    }

    #[test]
    fn tokenizer_decodes_sentencepiece_and_byte_fallback() {
        let tok = CohereAsrTokenizer {
            id_to_piece: vec![
                "<|endoftext|>".into(),
                "▁Hello".into(),
                "▁".into(),
                "<0xC3>".into(),
                "<0xA9>".into(),
            ],
            piece_to_id: HashMap::new(),
            special_ids: [0u32].into_iter().collect(),
        };
        assert_eq!(tok.decode(&[1, 2, 3, 4, 0]), "Hello é");
    }
}
