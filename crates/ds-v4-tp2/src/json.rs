use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    pub fn as_obj(&self) -> Option<&HashMap<String, Json>> {
        match self { Json::Obj(m) => Some(m), _ => None }
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self { Json::Arr(a) => Some(a), _ => None }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self { Json::Str(s) => Some(s), _ => None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self { Json::Num(n) => Some(*n), _ => None }
    }
    pub fn as_i64(&self) -> Option<i64> {
        self.as_f64().map(|x| x as i64)
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|x| x as usize)
    }
    pub fn get(&self, k: &str) -> Option<&Json> {
        self.as_obj()?.get(k)
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], 32 | 9 | 13 | 10) {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }
    fn parse_val(&mut self) -> Result<Json, String> {
        match self.peek().ok_or("unexpected EOF")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(Json::Str),
            b't' => { self.i += 4; Ok(Json::Bool(true)) }
            b'f' => { self.i += 5; Ok(Json::Bool(false)) }
            b'n' => { self.i += 4; Ok(Json::Null) }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {} at {}", c as char, self.i)),
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') { return Err("expected quote".into()); }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { return Ok(out); }
            if c == 92u8 {
                if self.i >= self.b.len() { return Err("unterminated escape".into()); }
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    92u8 => out.push(92u8 as char),
                    b'/' => out.push('/'),
                    b'n' => out.push(10u8 as char),
                    b'r' => out.push(13u8 as char),
                    b't' => out.push(9u8 as char),
                    b'b' => out.push(8u8 as char),
                    b'f' => out.push(12u8 as char),
                    b'u' => {
                        if self.i + 4 > self.b.len() { return Err("bad unicode escape".into()); }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.i += 4;
                        if let Some(ch) = char::from_u32(code) { out.push(ch); }
                    }
                    other => out.push(other as char),
                }
            } else {
                let start = self.i - 1;
                while self.i < self.b.len() && self.b[self.i] >= 0x80 && (self.b[self.i] & 0xC0) == 0x80 {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
                out.push_str(s);
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        let n: f64 = s.parse().map_err(|e| format!("bad num {s}: {e}"))?;
        Ok(Json::Num(n))
    }
    fn parse_arr(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut arr = Vec::new();
        if self.peek() == Some(b']') { self.i += 1; return Ok(Json::Arr(arr)); }
        loop {
            arr.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b']') => { self.i += 1; return Ok(Json::Arr(arr)); }
                _ => return Err(format!("expected , or ] at {}", self.i)),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') { self.i += 1; return Ok(Json::Obj(map)); }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') { return Err(format!("expected : at {}", self.i)); }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b'}') => { self.i += 1; return Ok(Json::Obj(map)); }
                _ => return Err(format!("expected , or }} at {}", self.i)),
            }
        }
    }
}

pub fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    p.parse_val()
}
