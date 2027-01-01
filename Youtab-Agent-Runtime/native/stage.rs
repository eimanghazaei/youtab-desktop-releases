//! Windows x64 staging for locked wheels and the embedded Python runtime.
use std::{fs, io, path::{Path, PathBuf}, sync::atomic::{AtomicUsize, Ordering}, thread, time::Instant};
use std::os::windows::fs::MetadataExt;

// The Windows x64 installation drops these foreign binaries. Select the
// target before signing so the verifier can still reject every extra file.
fn excluded_member(path: &Path) -> bool {
    // Pillow 13 still contains GHSA-rr9w-vmjp-9cg9. The desktop uses
    // image decoding and resizing, never the optional ImageMath evaluator.
    // Exclude only the scientific libraries' own test trees. Other
    // packages may expose a production API with the same directory name.
    if ["numpy", "scipy", "sklearn"].iter().any(|name| path.starts_with(name))
        && path.parent().is_some_and(|p| p.iter().any(|part| part == "tests")) {
        return true;
    }
    matches!(path.to_str(), Some(
        r"PIL\_imagingmath.cp311-win_amd64.pyd" | r"PIL\ImageMath.py" | r"PIL\_imagingmath.pyi" |
        r"pvporcupine\lib\mac\arm64\libpv_porcupine.dylib" |
        r"pvporcupine\lib\raspberry-pi\cortex-a53-aarch64\libpv_porcupine.so" |
        r"pvporcupine\lib\raspberry-pi\cortex-a72-aarch64\libpv_porcupine.so" |
        r"pvporcupine\lib\raspberry-pi\cortex-a76-aarch64\libpv_porcupine.so" |
        r"pvporcupine\lib\windows\arm64\libpv_porcupine.dll" |
        r"setuptools\cli-arm64.exe" | r"setuptools\gui-arm64.exe"
    ))
}

#[test]
fn keep_native_and_unrelated_paths() {
    assert!(excluded_member(Path::new("numpy/core/tests/data.py")));
    assert!(!excluded_member(Path::new("numpy/testing/__init__.py")));
    assert!(!excluded_member(Path::new("third_party/tests/data.py")));
    assert!(excluded_member(Path::new(r"PIL\_imagingmath.cp311-win_amd64.pyd")));
    assert!(!excluded_member(Path::new(r"PIL\_imaging.cp311-win_amd64.pyd")));
    assert!(excluded_member(Path::new(r"setuptools\cli-arm64.exe")));
    assert!(!excluded_member(Path::new(r"setuptools\cli-64.exe")));
    assert!(!excluded_member(Path::new(r"other\cli-arm64.exe")));
    assert!(!excluded_member(Path::new(r"pvporcupine\lib\windows\amd64\libpv_porcupine.dll")));
}

fn collect(src: &Path, dst: &Path, stdlib: bool, archived: &[String], jobs: &mut Vec<(PathBuf, PathBuf)>) -> io::Result<()> {
    fs::create_dir(dst)?;
    for item in fs::read_dir(src)? {
        let entry = item?;
        let name = entry.file_name();
        let lower = name.to_string_lossy().to_ascii_lowercase();
        if lower == "__pycache__" || lower.ends_with(".pyc") || lower == "test.key" { continue; }
        if stdlib && matches!(lower.as_str(), "site-packages" | "test" | "tests") {
            continue;
        }
        let meta = entry.metadata()?;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(io::Error::other("reparse point in dependency cache"));
        }
        let target = dst.join(&name);
        if meta.is_dir() {
            // Archived packages already live inside the signed Python ZIP.
            // Avoid traversing or creating an empty parallel directory tree.
            if archived.iter().any(|package| name == package.as_str()) { continue; }
            collect(&entry.path(), &target, stdlib, &[], jobs)?;
        } else if meta.is_file() {
            jobs.push((entry.path(), target));
        } else {
            return Err(io::Error::other("unexpected dependency file type"));
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let start = Instant::now();
    // Discard the executable token. Only absolute build inputs are accepted.
    let mut args = winsafe::CommandLineToArgv(&winsafe::GetCommandLine())
        .map_err(io::Error::other)?.into_iter().skip(1);
    let source = PathBuf::from(args.next().expect("source"));
    if !source.is_absolute() || fs::symlink_metadata(&source)?.file_attributes() & 0x400 != 0 {
        return Err(io::Error::other("reparse point at staging root"));
    }
    let src = fs::canonicalize(source)?;
    let dst = PathBuf::from(args.next().expect("destination"));
    // The packager has already written these source-only packages into
    // python311.zip. Only top-level package names are accepted here.
    let mut archived = Vec::new();
    let stdlib = match args.next() {
        Some(mode) if mode == "--archived" => {
            for name in args.by_ref() {
                if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    return Err(io::Error::other("invalid archived package"));
                }
                archived.push(name);
            }
            false
        }
        None => false,
        Some(mode) if mode == "--stdlib" => true,
        _ => return Err(io::Error::other("unknown staging mode")),
    };
    let parent = dst.parent().ok_or_else(|| io::Error::other("missing parent"))?;
    if args.next().is_some() || !dst.is_absolute() || fs::canonicalize(parent)?.starts_with(&src) {
        return Err(io::Error::other("invalid staging destination"));
    }
    let mut jobs = Vec::new();
    collect(&src, &dst, stdlib, &archived, &mut jobs)?;
    if !stdlib && cfg!(target_arch = "x86_64") {
        jobs.retain(|(file, _)| {
            let rel = file.strip_prefix(&src).expect("staged input");
            !excluded_member(rel)
        });
    }
    let next = AtomicUsize::new(0);
    let workers = thread::available_parallelism()?.get().min(4);
    thread::scope(|s| -> io::Result<()> {
        let tasks: Vec<_> = (0..workers).map(|_| s.spawn(|| -> io::Result<()> {
            while let Some((from, to)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                let expected = fs::metadata(from)?.len();
                if fs::copy(from, to)? != expected || fs::metadata(to)?.len() != expected {
                    return Err(io::Error::other("staged file length mismatch"));
                }
            }
            Ok(())
        })).collect();
        for task in tasks { task.join().expect("copy worker")?; }
        Ok(())
    })?;
    println!("Rust staged {} files with {workers} workers in {:?}", jobs.len(), start.elapsed());
    Ok(())
}
