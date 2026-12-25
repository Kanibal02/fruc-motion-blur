//! The Inno Setup installer that `packaging\build.ps1` appends to `fmb-setup.exe`:
//! `[our exe][the installer][facts as JSON][their length, u32][MARK]`.

use sha2::{Digest as _, Sha256};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MARK: &[u8; 9] = b"FMBSETUP1";

#[derive(Debug)]
pub struct Payload {
    file: File,
    start: u64,
    size: u64,
    sha256: String,
    /// Bytes the installed program takes.
    pub installed: u64,
}

const DAMAGED: &str = "This download is damaged. Please download the installer again.";

fn damaged() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, DAMAGED)
}

impl Payload {
    pub fn open(exe: &Path) -> io::Result<Self> {
        let mut file = File::open(exe)?;
        let tail = 4 + MARK.len() as u64;
        let end = file.seek(SeekFrom::End(0))?;
        let at = end.checked_sub(tail).ok_or_else(damaged)?;
        file.seek(SeekFrom::Start(at))?;
        let mut n = [0; 4];
        let mut mark = [0; MARK.len()];
        file.read_exact(&mut n)?;
        file.read_exact(&mut mark)?;
        let n = u64::from(u32::from_le_bytes(n));
        if &mark != MARK || n > 4096 {
            return Err(damaged());
        }
        let facts_at = at.checked_sub(n).ok_or_else(damaged)?;
        file.seek(SeekFrom::Start(facts_at))?;
        let mut facts = vec![0; n as usize];
        file.read_exact(&mut facts)?;
        let facts: serde_json::Value = serde_json::from_slice(&facts).map_err(|_| damaged())?;
        let number = |k: &str| facts[k].as_u64().ok_or_else(damaged);
        let size = number("size")?;
        Ok(Self {
            file,
            start: facts_at.checked_sub(size).ok_or_else(damaged)?,
            size,
            sha256: facts["sha256"].as_str().ok_or_else(damaged)?.to_owned(),
            installed: number("installed")?,
        })
    }

    /// Writes the installer to the new file `to` and checks it; `progress` gets 0 to 1.
    pub fn extract(&mut self, to: &Path, progress: &dyn Fn(f32)) -> io::Result<()> {
        let mut out = File::create_new(to)?;
        self.file.seek(SeekFrom::Start(self.start))?;
        let mut sum = Sha256::new();
        let mut buf = vec![0; 1 << 20];
        let mut left = self.size;
        while left > 0 {
            let n = left.min(buf.len() as u64) as usize;
            self.file.read_exact(&mut buf[..n]).map_err(|_| damaged())?;
            sum.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            left -= n as u64;
            progress(1.0 - left as f32 / self.size as f32);
        }
        out.flush()?;
        if !fmb_update::sha256_hex(&sum.finalize()).eq_ignore_ascii_case(&self.sha256) {
            return Err(damaged());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_appended_comes_out_again() {
        let dir = std::env::temp_dir().join(format!("fmb-payload-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let inner: Vec<u8> = (0..3_000_000u32).map(|i| (i % 253) as u8).collect();
        let build = |inner: &[u8], sum: &str| {
            let mut v = b"MZ our own program".to_vec();
            v.extend(inner);
            let size = inner.len();
            let facts = format!(r#"{{"size":{size},"sha256":"{sum}","installed":7}}"#);
            v.extend(facts.as_bytes());
            v.extend((facts.len() as u32).to_le_bytes());
            v.extend(MARK);
            v
        };
        let exe = dir.join("setup.exe");
        let out = dir.join("inner.exe");
        let sum = fmb_update::sha256_of(&inner);
        std::fs::write(&exe, build(&inner, &sum)).unwrap();
        let mut p = Payload::open(&exe).unwrap();
        assert_eq!(p.installed, 7);
        let last = std::cell::Cell::new(0.0);
        p.extract(&out, &|t| last.set(t)).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), inner);
        assert_eq!(last.get(), 1.0);
        // never over a file that is there
        assert!(p.extract(&out, &|_| {}).is_err());
        std::fs::remove_file(&out).unwrap();
        // one byte changed
        let mut bad = build(&inner, &sum);
        bad[1000] ^= 1;
        std::fs::write(&exe, &bad).unwrap();
        assert!(Payload::open(&exe).unwrap().extract(&out, &|_| {}).is_err());
        // cut off, or nothing appended
        std::fs::write(&exe, &bad[..bad.len() - 5]).unwrap();
        assert!(Payload::open(&exe).is_err());
        std::fs::write(&exe, b"MZ").unwrap();
        assert!(Payload::open(&exe).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
