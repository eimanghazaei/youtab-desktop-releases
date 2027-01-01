//! Electron and the packager use the same inventory algorithm. The helper
//! accepts only fixed desktop actions. Credentials never belong in arguments.
use sha2::{Digest, Sha256};
use std::{env, fs, io, os::windows::fs::MetadataExt, path::Path};

// Reject junctions as well as symlinks before descending. Canonicalizing a
// junction first would hide the fact that its target is outside the package.
fn metadata(path: &Path) -> io::Result<fs::Metadata> {
    let m = fs::symlink_metadata(path)?;
    if m.file_attributes() & 0x400 != 0 {
        return Err(io::Error::other("linked runtime member"));
    }
    Ok(m)
}

// Windows already returns file attributes with directory entries. Avoid an
// additional stat for every dependency and reject links before recursion.
fn collect(dir: &Path, paths: &mut Vec<(std::path::PathBuf, u64)>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let m = entry.metadata()?;
        if m.file_attributes() & 0x400 != 0 {
            return Err(io::Error::other("linked runtime member"));
        }
        if m.is_dir() {
            collect(&entry.path(), paths)?;
        } else if m.is_file() {
            paths.push((entry.path(), m.len()));
        } else {
            return Err(io::Error::other("unexpected runtime member"));
        }
    }
    Ok(())
}

// Hash files independently so slow reads do not serialize the whole startup.
// Each worker keeps one buffer. Sorting by relative path makes the final
// inventory independent of worker count, scheduling and installation drive.
fn hash_tree(root: &Path, paths: &[(std::path::PathBuf, u64)]) -> io::Result<String> {
    use std::{io::Read, sync::atomic::{AtomicUsize, Ordering}, thread};
    // Queue large reads first so a slow DLL does not leave every other
    // worker idle at the end. Each digest still occupies its original slot.
    let mut order: Vec<_> = (0..paths.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(paths[i].1));
    let next = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let mut leaves = thread::scope(|scope| -> io::Result<Vec<_>> {
        let mut tasks = Vec::new();
        // On cold Windows installs each open can wait for filesystem filters.
        // Overlap those waits, bounding total scratch buffers to 4 MiB. Keep
        // the digest order independent of the order in which reads finish.
        let workers = (thread::available_parallelism()?.get() * 4).clamp(4, 32).min(paths.len());

        for _ in 0..workers {
            tasks.push(scope.spawn(|| -> io::Result<Vec<_>> {
                let mut leaves = Vec::new();
                // Aggregate worker time separately from wall time. No file names
                // or contents leave the verifier.
                let mut io_time = std::time::Duration::ZERO;
                let mut sha_time = std::time::Duration::ZERO;
                let mut open_time = std::time::Duration::ZERO;
                let mut slowest = std::time::Duration::ZERO;
                let mut buffer = vec![0u8; 128 * 1024];
                loop {
                    let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                    let (path, expected_len) = &paths[i];
                    let name = path.strip_prefix(root).unwrap().to_str()
                        .ok_or_else(|| io::Error::other("invalid member name"))?;
                    let mut hash = Sha256::new();
                    hash.update((name.len() as u64).to_le_bytes());
                    hash.update(name.as_bytes());
                    // Do not follow a link swapped in after enumeration. Keep writers
                    // and deleters off this particular handle while we read it.
                    use std::os::windows::fs::OpenOptionsExt;
                    const OPEN_REPARSE_POINT: u32 = 0x00200000;
                    const SEQUENTIAL_SCAN: u32 = 0x08000000;
                    let opening = std::time::Instant::now();
                    let mut file = fs::OpenOptions::new().read(true).share_mode(1)
                        .custom_flags(OPEN_REPARSE_POINT | SEQUENTIAL_SCAN).open(path)?;
                    let info = file.metadata()?;
                    if !info.is_file() || info.len() != *expected_len || info.file_attributes() & 0x400 != 0 {
                        return Err(io::Error::other("linked runtime member"));
                    }
                    let elapsed = opening.elapsed();
                    open_time += elapsed;
                    slowest = slowest.max(elapsed);
                    io_time += elapsed;
                    // Avoid the second (EOF) syscall for every small file.
                    // The handle denies concurrent writes and deletes.
                    let mut remaining = *expected_len;
                    while remaining != 0 {
                        let reading = std::time::Instant::now();
                        let chunk = remaining.min(buffer.len() as u64) as usize;
                        file.read_exact(&mut buffer[..chunk])?;
                        let n = chunk;
                        remaining -= n as u64;
                        io_time += reading.elapsed();
                        let hashing = std::time::Instant::now();
                        hash.update(&buffer[..n]);
                        sha_time += hashing.elapsed();
                    }
                    leaves.push((i, hash.finalize()));
                    // Count only completed reads. Progress is never an admission
                    // signal. Only the final signed digest can unlock execution.
                    let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                    if done % 256 == 0 || done == paths.len() {
                        eprintln!("checked={done}/{}", paths.len());
                    }
                }
                eprintln!("io_ms={} sha_ms={} open_ms={} max_open_ms={}",
                    io_time.as_millis(), sha_time.as_millis(), open_time.as_millis(), slowest.as_millis());
                Ok(leaves)
            }));
        }
        let mut all = Vec::with_capacity(paths.len());
        for task in tasks {
            all.extend(task.join().map_err(|_| io::Error::other("inventory worker failed"))??);
        }
        Ok(all)
    })?;
    leaves.sort_unstable_by_key(|item| item.0);
    let mut hash = Sha256::new();
    for (_, digest) in leaves { hash.update(digest); }
    Ok(format!("{:x}", hash.finalize()))
}

// A digest alone could describe an incomplete build. Check the entry points
// needed by profile authentication, the server and both personal Work calls.
fn inventory(root: &Path) -> io::Result<String> {
    let started = std::time::Instant::now();
    metadata(root)?;
    let mut paths = Vec::new();
    for dir in ["runtime", "work-brain"] {
        let base = root.join(dir);
        metadata(&base)?;
        collect(&base, &mut paths)?;
    }
    for rel in [
        "runtime/python/python.exe", "runtime/python/python311.dll", "runtime/python/python311.zip",
        "runtime/youtab_agent_cli/main.py", "runtime/node/node.exe",
        "runtime/git/bin/bash.exe", "runtime/scripts/whatsapp-bridge/bridge.js",
        "work-brain/work_provider.py", "work-brain/work_calculation.py",
        "work-brain/app/brain/__init__.py",
    ] {
        let m = metadata(&root.join(rel))?;
        if !m.is_file() || m.len() == 0 {
            return Err(io::Error::other("missing runtime entry point"));
        }
    }
    // Keep sys.path independent of the working directory and host Python.
    let pth = fs::read_to_string(root.join("runtime/python/python311._pth"))?;
    if !pth.lines().eq(["DLLs", "python311.zip", "Lib", ".", "..", "Lib\\site-packages", "import site"]) {
        return Err(io::Error::other("unexpected Python import roots"));
    }
    paths.sort_unstable();
    eprintln!("inventory_ms={} files={}", started.elapsed().as_millis(), paths.len());
    hash_tree(root, &paths)
}

// Work passes bytes over a private pipe. File names, account identifiers
// and questions never enter the command line or the process environment.
fn work_hashes(lengths: &[std::ffi::OsString], mut input: impl io::Read) -> io::Result<String> {
    if !matches!(lengths.len(), 1..=3) {
        return Err(io::Error::other("invalid attachment count"));
    }
    let mut buffer = [0u8; 65536];
    let mut hashes = Vec::new();
    for length in lengths {
        let mut remaining = length.to_str().and_then(|n| n.parse::<usize>().ok())
            .filter(|n| (1..=32 * 1024 * 1024).contains(n))
            .ok_or_else(|| io::Error::other("invalid attachment length"))?;
        let mut hash = Sha256::new();
        while remaining > 0 {
            let count = remaining.min(buffer.len());
            input.read_exact(&mut buffer[..count])?;
            hash.update(&buffer[..count]);
            remaining -= count;
        }
        hashes.push(format!("{:x}", hash.finalize()));
    }
    if input.read(&mut buffer[..1])? != 0 {
        return Err(io::Error::other("extra attachment bytes"));
    }
    // Brain identifies a workbook set by hashing the ordered hex digests.
    if hashes.len() > 1 {
        hashes.push(format!("{:x}", Sha256::digest(hashes.concat().as_bytes())));
    }
    Ok(hashes.join(" "))
}

// Keep the CLI surface private to Electron. Even a valid profile cannot
// select a provider, shell, Python module, alternate host or fixed port.
fn desktop_action(args: &[&str]) -> bool {
    let (profiled, action) = match args {
        ["--profile", name, tail @ ..] => {
            let valid = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
            if name.len() > 64 || !name.bytes().next().is_some_and(valid)
                || !name.bytes().all(|c| valid(c) || c == b'_' || c == b'-') {
                return false;
            }
            (true, tail)
        }
        _ => (false, args),
    };
    match action {
        ["serve", "--host", "127.0.0.1", "--port", "0"] => true,
        ["auth", "profile-inference-token"] | ["auth", "profile-inference-token", "--clear"] => profiled,
        _ => false,
    }
}

// Join the job before creating any child. Windows then puts even a child
// that starts immediately in the job. Closing Electron's supervisor via
// TerminateProcess closes its last job handle and stops the entire tree.
fn own_process_tree() -> io::Result<()> {
    // Keep ownership until process exit. Dropping the job here would kill
    // this supervisor as well as any children assigned to the job.
    let mut limits = win32job::ExtendedLimitInfo::new();
    limits.limit_kill_on_job_close();
    let job = win32job::Job::create_with_limit_info(&mut limits).map_err(io::Error::other)?;
    job.assign_current_process().map_err(io::Error::other)?;
    std::mem::forget(job);
    Ok(())
}

fn supervise(root: &Path, args: &[std::ffi::OsString]) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    let action: Vec<_> = args.iter().map(|arg| arg.to_str().unwrap_or("")).collect();
    let work = match action.as_slice() {
        ["--work-calculation"] => Some("work_calculation.py"),
        ["--work-provider"] => Some("work_provider.py"),
        _ => None,
    };
    if work.is_none() && !desktop_action(&action) {
        return Err(io::Error::other("invalid desktop action"));
    }
    let runtime = root.join("runtime");
    let python = runtime.join("python/python.exe");
    for dir in [root, &runtime, &runtime.join("python")] {
        if !metadata(dir)?.is_dir() { return Err(io::Error::other("invalid runtime directory")); }
    }
    if !metadata(&python)?.is_file() { return Err(io::Error::other("invalid interpreter")); }
    own_process_tree()?;
    // Inherit only the pipes and scoped environment prepared by the main
    // process. Profile credentials stay on stdin. Never parse a shell string.
    let mut command = std::process::Command::new(python);
    command.creation_flags(0x08000000).args(["-I", "-B"]);
    if let Some(script) = work {
        // Only installed entry points may receive the private stdin stream.
        let dir = root.join("work-brain");
        if !metadata(&dir)?.is_dir() || !metadata(&dir.join(script))?.is_file() {
            return Err(io::Error::other("missing Work entry point"));
        }
        command.arg(dir.join(script));
        if script == "work_calculation.py" {
            let home = env::var_os("YOUTAB_AGENT_HOME").map(std::path::PathBuf::from)
                .filter(|p| p.is_absolute()).ok_or_else(|| io::Error::other("missing Work profile"))?;
            command.arg(home);
        }
    } else {
        command.args(["-m", "youtab_agent_cli.main"]).args(action);
    }
    let status = command
        .env_remove("PYTHONHOME").env_remove("PYTHONPATH")
        .env_remove("NODE_OPTIONS").env_remove("NODE_PATH")
        .env("PYTHONNOUSERSITE", "1").env("YOUTAB_STANDALONE", "1")
        .env("YOUTAB_AGENT_DISABLE_LAZY_INSTALLS", "1")
        .status()?;
    std::process::exit(status.code().unwrap_or(1))
}

// The Electron build's libuv also reports access-time changes. Windows can
// update those on our own reads. notify's Windows filter requests names,
// creation, attributes, size, last write and security but not last access.
// Treat overflow, unwatch and every error as loss of coverage. No path or
// file content crosses the process boundary.
fn observe(root: &Path) -> io::Result<()> {
    use notify::{RecursiveMode, Watcher};
    use std::io::{BufRead, Write};
    metadata(root)?;
    let mut watcher = notify::recommended_watcher(|event: notify::Result<notify::Event>| {
        let signal = match event {
            Ok(e) if !e.need_rescan() => "changed",
            _ => "invalid",
        };
        println!("{signal}");
        if signal == "invalid" { std::process::exit(1); }
    }).map_err(io::Error::other)?;
    watcher.watch(root, RecursiveMode::Recursive).map_err(io::Error::other)?;
    // Acknowledge only after Windows has armed the recursive read. EOF
    // releases the watcher when Electron exits, including abnormal shutdown.
    println!("armed");
    io::stdout().flush()?;
    for line in io::stdin().lock().lines() {
        if line? != "barrier" { return Err(io::Error::other("invalid watcher request")); }
        // Confirm the watcher thread is still serving requests before admission.
        if watcher.watched_paths().map_err(io::Error::other)?.is_empty() {
            return Err(io::Error::other("lost runtime watch"));
        }
        println!("active");
        io::stdout().flush()?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    // Resolving relative to the installed executable prevents the caller
    // from substituting a checkout or selecting a runtime through PATH.
    let module = winsafe::HINSTANCE::GetModuleHandle(None).map_err(io::Error::other)?;
    let exe = std::path::PathBuf::from(module.GetModuleFileName().map_err(io::Error::other)?);
    if !exe.is_absolute() || !metadata(&exe)?.is_file() {
        return Err(io::Error::other("invalid module path"));
    }
    let root = exe.parent().ok_or_else(|| io::Error::other("missing resources"))?;
    // Packaging requests only the digest. Electron supplies the signed
    // digest and gets a fixed launch policy only after the comparison.
    let args: Vec<std::ffi::OsString> = winsafe::CommandLineToArgv(&winsafe::GetCommandLine())
        .map_err(io::Error::other)?.into_iter().skip(1).map(Into::into).collect();
    match args.as_slice() {
        [mode] if mode == "--observe" => observe(root)?,
        [mode, action @ ..] if mode == "--desktop" && action.first().is_some_and(|s| !s.to_string_lossy().starts_with("--work-")) => supervise(root, action)?,
        [mode] if mode == "--work-provider" || mode == "--work-calculation" => supervise(root, &args)? ,
        [mode, lengths @ ..] if mode == "--work-hashes" => {
            println!("{}", work_hashes(lengths, io::stdin().lock())?);
        }
        [] => println!("{}", inventory(root)?),
        [mode, expected] if mode == "--admit" => {
            let digest = inventory(root)?;
            if expected.to_str() != Some(&digest) {
                return Err(io::Error::other("runtime integrity mismatch"));
            }
            println!("{digest}");
            println!("python/python.exe");
            println!("git/bin/bash.exe");
            println!("python;node;git/cmd;git/bin");
            println!("-I -B -m youtab_agent_cli.main");
        }
        _ => return Err(io::Error::other("invalid guard request")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restricted_desktop_actions() {
        assert!(desktop_action(&["serve", "--host", "127.0.0.1", "--port", "0"]));
        assert!(desktop_action(&["--profile", "team-2", "serve", "--host", "127.0.0.1", "--port", "0"]));
        assert!(desktop_action(&["--profile", "default", "auth", "profile-inference-token", "--clear"]));
        assert!(!desktop_action(&["--profile", "../user", "auth", "profile-inference-token"]));
        assert!(!desktop_action(&["serve", "--host", "0.0.0.0", "--port", "0"]));
        assert!(!desktop_action(&["auth", "profile-inference-token"]));
        assert!(!desktop_action(&["--profile", "p", "auth", "profile-inference-token", "--key", "x"]));
    }

    #[test]
    fn pair_digest_binds_order() {
        let lengths = ["1".into(), "1".into()];
        let pair = work_hashes(&lengths, &b"ab"[..]).unwrap();
        assert_eq!(pair.split_whitespace().count(), 3);
        assert_ne!(pair, work_hashes(&lengths, &b"ba"[..]).unwrap());
    }

    #[test]
    fn reject_invalid_frames() {
        for sizes in [vec!["0"], vec!["33554433"], vec!["1", "1", "1", "1"], vec!["1"], vec!["3"]] {
            let sizes: Vec<_> = sizes.into_iter().map(std::ffi::OsString::from).collect();
            assert!(work_hashes(&sizes, &b"ab"[..]).is_err());
        }
    }

    // The existing unpacked tree stays read-only. This smoke check measures
    // inventory cost without blessing the old package as a trusted release.
    #[test]
    #[ignore = "requires an existing unpacked Windows payload"]
    fn inspect_existing_payload() {
        let root = env::var_os("YOUTAB_READ_ONLY_RESOURCES").unwrap();
        let start = std::time::Instant::now();
        let digest = inventory(Path::new(&root)).unwrap();
        println!("inventory {digest} in {:?}", start.elapsed());
        assert_eq!(digest.len(), 64);
    }
}
