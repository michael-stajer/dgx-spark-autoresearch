use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use crate::json::parse_json;

/// Exact DeepSeek-V4-Flash-0731 ByteLevel BPE tokenizer loaded from `tokenizer.json`.
pub struct Tokenizer {
    vocab: HashMap<String, i32>,
    id_to_bytes: Vec<Vec<u8>>,
    merges: HashMap<(String, String), usize>,
    added_tokens: Vec<(String, i32)>,
    byte_to_char: [char; 256],
    piece_cache: Mutex<HashMap<String, Vec<i32>>>,
    pub bos_id: i32,
    pub eos_id: i32,
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' { bs.push(b); }
    for b in 0xA1u8..=0xACu8 { bs.push(b); }
    for b in 0xAEu8..=0xFFu8 { bs.push(b); }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let bu = b as u8;
        if !bs.contains(&bu) {
            bs.push(bu);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

fn is_cjk_or_kana(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FA5).contains(&u)
        || (0x3040..=0x309F).contains(&u)
        || (0x30A0..=0x30FF).contains(&u)
}

fn is_ascii_punct_class(c: char) -> bool {
    matches!(
        c,
        '!' | '"' | '#' | '$' | '%' | '&' | '\'' | '(' | ')' | '*' | '+' | ','
        | '-' | '.' | '/' | ':' | ';' | '<' | '=' | '>' | '?' | '@' | '['
        | '\\' | ']' | '^' | '_' | '`' | '{' | '|' | '}' | '~'
    )
}

fn is_unicode_mark(c: char) -> bool {
    let u = c as u32;
    (0x0300..=0x036F).contains(&u)
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
}

fn is_punct_or_symbol(c: char) -> bool {
    if is_ascii_punct_class(c) {
        return true;
    }
    let u = c as u32;
    if c.is_alphanumeric() || c.is_whitespace() || c.is_control() || is_unicode_mark(c) {
        return false;
    }
    (0x00A1..=0x00BF).contains(&u)
        || (0x2000..=0x2BFF).contains(&u)
        || (0x3000..=0x303F).contains(&u)
        || (0xFE00..=0xFE6F).contains(&u)
        || (0xFF01..=0xFF0F).contains(&u)
        || (0xFF1A..=0xFF20).contains(&u)
        || (0xFF3B..=0xFF40).contains(&u)
        || (0xFF5B..=0xFF65).contains(&u)
        || u >= 0x1F000
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn split_numbers<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut start = 0usize;
    let mut it = s.char_indices().peekable();
    while let Some(&(idx, ch)) = it.peek() {
        if ch.is_numeric() {
            if idx > start { out.push(&s[start..idx]); }
            let num_start = idx;
            let mut count = 0usize;
            let mut end = idx;
            while let Some(&(i2, c2)) = it.peek() {
                if c2.is_numeric() && count < 3 {
                    end = i2 + c2.len_utf8();
                    count += 1;
                    it.next();
                } else {
                    break;
                }
            }
            out.push(&s[num_start..end]);
            start = end;
        } else {
            it.next();
        }
    }
    if start < s.len() { out.push(&s[start..]); }
}

fn split_cjk<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut start = 0usize;
    let mut it = s.char_indices().peekable();
    while let Some(&(idx, ch)) = it.peek() {
        if is_cjk_or_kana(ch) {
            if idx > start { out.push(&s[start..idx]); }
            let c_start = idx;
            let mut end = idx;
            while let Some(&(i2, c2)) = it.peek() {
                if is_cjk_or_kana(c2) {
                    end = i2 + c2.len_utf8();
                    it.next();
                } else {
                    break;
                }
            }
            out.push(&s[c_start..end]);
            start = end;
        } else {
            it.next();
        }
    }
    if start < s.len() { out.push(&s[start..]); }
}

fn split_main_regex<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut unmatched_start = 0usize;
    let byte_pos = |idx: usize| -> usize { if idx < n { chars[idx].0 } else { s.len() } };

    while i < n {
        let c = chars[i].1;
        let mut matched_end: Option<usize> = None;

        // Alt 1: [ASCII_PUNCT][A-Za-z]+
        if is_ascii_punct_class(c) && i + 1 < n && chars[i + 1].1.is_ascii_alphabetic() {
            let mut j = i + 2;
            while j < n && chars[j].1.is_ascii_alphabetic() { j += 1; }
            matched_end = Some(j);
        }

        // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if matched_end.is_none() {
            let can_prefix = c != '\r' && c != '\n' && !is_letter(c) && !is_punct_or_symbol(c);
            if can_prefix && i + 1 < n && (is_letter(chars[i + 1].1) || is_unicode_mark(chars[i + 1].1)) {
                let mut j = i + 2;
                while j < n && (is_letter(chars[j].1) || is_unicode_mark(chars[j].1)) { j += 1; }
                matched_end = Some(j);
            } else if is_letter(c) || is_unicode_mark(c) {
                let mut j = i + 1;
                while j < n && (is_letter(chars[j].1) || is_unicode_mark(chars[j].1)) { j += 1; }
                matched_end = Some(j);
            }
        }

        // Alt 3: ` ?[\p{P}\p{S}]+[\r\n]*`
        if matched_end.is_none() {
            if c == ' ' && i + 1 < n && is_punct_or_symbol(chars[i + 1].1) {
                let mut j = i + 2;
                while j < n && is_punct_or_symbol(chars[j].1) { j += 1; }
                while j < n && (chars[j].1 == '\r' || chars[j].1 == '\n') { j += 1; }
                matched_end = Some(j);
            } else if is_punct_or_symbol(c) {
                let mut j = i + 1;
                while j < n && is_punct_or_symbol(chars[j].1) { j += 1; }
                while j < n && (chars[j].1 == '\r' || chars[j].1 == '\n') { j += 1; }
                matched_end = Some(j);
            }
        }

        // Alt 4..6: `\s*[\r\n]+ | \s+(?!\S) | \s+`
        if matched_end.is_none() && c.is_whitespace() {
            let mut j = i;
            let mut last_nl: Option<usize> = None;
            while j < n && chars[j].1.is_whitespace() {
                if chars[j].1 == '\r' || chars[j].1 == '\n' { last_nl = Some(j + 1); }
                j += 1;
            }
            if let Some(nl_end) = last_nl {
                matched_end = Some(nl_end);
            } else if j < n && (j - i) > 1 {
                matched_end = Some(j - 1);
            } else {
                matched_end = Some(j);
            }
        }

        if let Some(end_idx) = matched_end {
            let bs = byte_pos(i);
            let be = byte_pos(end_idx);
            if bs > unmatched_start { out.push(&s[unmatched_start..bs]); }
            out.push(&s[bs..be]);
            i = end_idx;
            unmatched_start = be;
        } else {
            i += 1;
        }
    }
    if unmatched_start < s.len() { out.push(&s[unmatched_start..]); }
}

impl Tokenizer {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("tokenizer.json");
        let text = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let root = parse_json(&text)?;
        let (byte_to_char, char_to_byte) = build_byte_tables();

        let model = root.get("model").ok_or("missing model in tokenizer.json")?;
        let vocab_obj = model.get("vocab").and_then(|v| v.as_obj()).ok_or("missing vocab")?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len() + 2048);
        let mut max_id = 0usize;
        for (k, v) in vocab_obj {
            let id = v.as_i64().ok_or("bad vocab id")? as i32;
            if id as usize > max_id { max_id = id as usize; }
            vocab.insert(k.clone(), id);
        }

        let mut added_tokens: Vec<(String, i32)> = Vec::new();
        let mut id_to_special: HashMap<i32, String> = HashMap::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for item in arr {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|v| v.as_i64()),
                    item.get("content").and_then(|v| v.as_str()),
                ) {
                    let id32 = id as i32;
                    if id as usize > max_id { max_id = id as usize; }
                    vocab.insert(content.to_string(), id32);
                    id_to_special.insert(id32, content.to_string());
                    if !content.starts_with("<｜place▁holder▁no▁") {
                        added_tokens.push((content.to_string(), id32));
                    }
                }
            }
        }
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut id_to_bytes = vec![Vec::new(); max_id + 1];
        for (tok_str, &id) in &vocab {
            if let Some(sp) = id_to_special.get(&id) {
                id_to_bytes[id as usize] = sp.as_bytes().to_vec();
            } else {
                let mut bytes = Vec::with_capacity(tok_str.len());
                for ch in tok_str.chars() {
                    if let Some(&b) = char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                id_to_bytes[id as usize] = bytes;
            }
        }

        let merges_arr = model.get("merges").and_then(|v| v.as_arr()).ok_or("missing merges")?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, m) in merges_arr.iter().enumerate() {
            if let Some(s) = m.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(pair) = m.as_arr() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let bos_id = *vocab.get("<｜begin▁of▁sentence｜>").unwrap_or(&0);
        let eos_id = *vocab.get("<｜end▁of▁sentence｜>").unwrap_or(&1);

        eprintln!(
            "[tokenizer] loaded vocab={} merges={} active_special={} bos={} eos={}",
            vocab.len(), merges.len(), added_tokens.len(), bos_id, eos_id
        );

        Ok(Self {
            vocab,
            id_to_bytes,
            merges,
            added_tokens,
            byte_to_char,
            piece_cache: Mutex::new(HashMap::with_capacity(4096)),
            bos_id,
            eos_id,
        })
    }

    fn bpe_encode_piece(&self, piece: &str) -> Vec<i32> {
        if let Ok(cache) = self.piece_cache.lock() {
            if let Some(hit) = cache.get(piece) { return hit.clone(); }
        }
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if word.len() > 1 {
            loop {
                let mut best_rank = usize::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for i in 0..word.len() - 1 {
                    let key = (word[i].clone(), word[i + 1].clone());
                    if let Some(&r) = self.merges.get(&key) {
                        if r < best_rank {
                            best_rank = r;
                            best_pair = Some(key);
                        }
                    }
                }
                let Some((a, b)) = best_pair else { break };
                let mut next = Vec::with_capacity(word.len());
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                        let mut merged = String::with_capacity(a.len() + b.len());
                        merged.push_str(&a);
                        merged.push_str(&b);
                        next.push(merged);
                        i += 2;
                    } else {
                        next.push(word[i].clone());
                        i += 1;
                    }
                }
                word = next;
                if word.len() == 1 { break; }
            }
        }

        let mut ids = Vec::with_capacity(word.len());
        for sym in &word {
            if let Some(&id) = self.vocab.get(sym) { ids.push(id); }
        }

        if let Ok(mut cache) = self.piece_cache.lock() {
            if cache.len() > 32768 { cache.clear(); }
            cache.insert(piece.to_string(), ids.clone());
        }
        ids
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<i32>) {
        if text.is_empty() { return; }
        let mut s1 = Vec::new();
        split_numbers(text, &mut s1);
        let mut s2 = Vec::new();
        for p in s1 { split_cjk(p, &mut s2); }
        let mut s3 = Vec::new();
        for p in s2 { split_main_regex(p, &mut s3); }
        for piece in s3 {
            if !piece.is_empty() { out.extend(self.bpe_encode_piece(piece)); }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;

        while pos < bytes.len() {
            let rem = &text[pos..];
            let b0 = bytes[pos];
            let mut matched: Option<(usize, i32)> = None;
            if b0 == b'<' || b0 == 0xEF {
                for (tok, id) in &self.added_tokens {
                    if rem.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if pos > plain_start {
                    self.encode_ordinary(&text[plain_start..pos], &mut out);
                }
                out.push(id);
                pos += len;
                plain_start = pos;
            } else {
                let ch_len = rem.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if plain_start < bytes.len() {
            self.encode_ordinary(&text[plain_start..], &mut out);
        }
        out
    }

    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id >= 0 && (id as usize) < self.id_to_bytes.len() {
            &self.id_to_bytes[id as usize]
        } else {
            &[]
        }
    }

    pub fn is_eos(&self, id: i32) -> bool {
        id == self.eos_id
    }

    pub fn decode_all(&self, ids: &[i32]) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id == self.bos_id || id == self.eos_id { continue; }
            buf.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::with_capacity(16) }
    }

    pub fn push(&mut self, tok: &Tokenizer, id: i32) -> String {
        if id == tok.bos_id || id == tok.eos_id { return String::new(); }
        self.pending.extend_from_slice(tok.token_bytes(id));
        self.drain(false)
    }

    pub fn finish(&mut self) -> String {
        self.drain(true)
    }

    fn drain(&mut self, flush: bool) -> String {
        if self.pending.is_empty() { return String::new(); }
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let mut out = String::new();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap());
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    self.pending.drain(..valid + err_len);
                    out.push_str(&self.drain(flush));
                } else if flush {
                    out.push('\u{FFFD}');
                    self.pending.clear();
                } else {
                    self.pending.drain(..valid);
                }
                out
            }
        }
    }
}
