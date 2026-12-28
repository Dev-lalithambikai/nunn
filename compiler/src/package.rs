//! Packages of Nunn code (decision 170). A package is a folder whose nunn.json gives its
//! name, version, licence and the SHA-512 of every file in it; tools/package.nn writes it.
//! Importing from such a folder checks the files first: a changed one is refused. The same
//! rules are in interpreter/packages.py and selfhost/packages.nn.

use crate::error::NunnError;
use crate::runtime::Value;
use crate::sha512;
use std::path::Path;

pub const MANIFEST: &str = "nunn.json";

struct Manifest {
    name: String,
    /// each file (from the package's folder) and its SHA-512 in hexadecimal
    files: Vec<(String, String)>,
}

fn hash(mut r: impl std::io::Read) -> std::io::Result<String> {
    Ok(sha512::of_reader(&mut r)?.iter().map(|b| format!("{:02x}", b)).collect())
}

/// The manifest, or None when it is not one.
fn read_manifest(folder: &Path) -> Option<Manifest> {
    let Value::Map(m) = crate::json::parse(&std::fs::read_to_string(folder.join(MANIFEST)).ok()?)? else { return None };
    let get = |key: &str| m.borrow().get(&Value::text(key)).cloned();
    let text = |v: Option<Value>| match v {
        Some(Value::Text(t)) if !t.is_empty() => Some(t.to_string()),
        _ => None,
    };
    let (name, _, _) = (text(get("name"))?, text(get("version"))?, text(get("licence"))?);
    let Some(Value::Map(fs)) = get("files") else { return None };
    let mut files = Vec::new();
    for (f, h) in fs.borrow().iter() {
        let (Value::Text(f), Value::Text(h)) = (f, h) else { return None };
        // (on Windows \ is a separator too, and C: a place of its own)
        if f.starts_with('/') || f.split('/').any(|part| part == "..") || (cfg!(windows) && f.contains(['\\', ':'])) {
            return None;
        }
        files.push((f.to_string(), h.to_string()));
    }
    Some(Manifest { name, files })
}

/// The source of the module at `path` for a program in folder `root`: Ok(None) when there is
/// no such file, a mistake when it belongs to a package and the package was changed. `all`
/// checks the package's other files too. A program inside a package is its author's, at work
/// on it, so that package's files are not checked.
pub fn read_module(path: &Path, root: &Path, line: usize, all: bool) -> Result<Option<String>, NunnError> {
    let src = match std::fs::read_to_string(path) {
        Ok(src) => src,
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            let name = path.file_stem().unwrap_or_default().to_string_lossy();
            return Err(NunnError::new(format!("module '{}' is not UTF-8 text", name), line).hint("save the file as UTF-8"));
        }
        Err(_) => return Ok(None),
    };
    let here = path.parent().and_then(|p| std::fs::canonicalize(p).ok());
    let (Some(here), Some(base)) = (here, path.file_name()) else { return Ok(Some(src)) };
    let Some(folder) = here.ancestors().find(|f| f.join(MANIFEST).exists()) else { return Ok(Some(src)) };
    if std::fs::canonicalize(root).map_or(false, |home| home.starts_with(folder)) {
        return Ok(Some(src));
    }
    let fail = |msg: String, hint: &str| Err(NunnError::new(msg, line).hint(hint));
    let Some(m) = read_manifest(folder) else {
        let shown = folder.file_name().unwrap_or_default().to_string_lossy();
        return fail(format!("the nunn.json of the package in folder '{}' is damaged", shown),
                    "it needs a name, a version, a licence and the SHA-512 of each file; tools/package.nn writes it");
    };
    let file = here.join(base);
    let rel = file.strip_prefix(folder).unwrap_or(&file).to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
    let Some((_, want)) = m.files.iter().find(|(f, _)| *f == rel) else {
        return fail(format!("{} is not one of the files of package '{}'", rel, m.name), "its nunn.json does not list it");
    };
    let changed = |f: &str| {
        fail(format!("package '{}' was changed: {} is not the file that was packed", m.name, f),
             "get the package again; if you made the change yourself, pack it again with tools/package.nn")
    };
    if hash(src.as_bytes()).ok().as_ref() != Some(want) {
        return changed(&rel);
    }
    for (f, h) in m.files.iter().filter(|_| all) {
        let full = folder.join(f);
        if !full.is_file() {
            return fail(format!("package '{}' is not complete: {} is missing", m.name, f), "get the package again");
        }
        if std::fs::File::open(&full).and_then(hash).ok().as_ref() != Some(h) {
            return changed(f);
        }
    }
    Ok(Some(src))
}
