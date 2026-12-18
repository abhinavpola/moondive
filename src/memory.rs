use anyhow::Result;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

const MAX_MEMORY_CHARS: usize = 4_000;

pub fn memory_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".moondive").join("memory.md"))
}

pub fn load_memory() -> String {
    let Some(path) = memory_path() else {
        return String::new();
    };
    let Ok(contents) = fs::read_to_string(path) else {
        return String::new();
    };
    let trimmed = contents.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.chars().count() <= MAX_MEMORY_CHARS {
        trimmed.to_string()
    } else {
        let tail: String = trimmed
            .chars()
            .rev()
            .take(MAX_MEMORY_CHARS)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        tail
    }
}

pub fn append_note(note: &str) -> Result<PathBuf> {
    let path = memory_path().ok_or_else(|| anyhow::anyhow!("HOME not set"))?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
    writeln!(file, "- {}", note.trim())?;
    Ok(path)
}
