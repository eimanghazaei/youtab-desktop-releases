"""Assemble the local Windows x64 pilot in electron-builder's existing output."""
import hashlib
import importlib.util
import marshal
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

from release import (
    REPO_ROOT, _PRIVATE_KEY_BLOCK, _SECRET_NAMES, _SECRET_SUFFIXES,
    _WHATSAPP_BRIDGE_FILES, _runtime_artifact_path_allowed,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(name, sha):
    source = Path(os.environ["YOUTAB_PACK_" + name]).resolve(strict=True)
    if digest(source) != sha:
        raise ValueError(f"Unexpected {name} archive")
    return source


def copy_sources(dest):
    # Runtime inputs now live in Git. Never package local additions.
    paths = subprocess.check_output(["git", "ls-files", "-z"])
    extra = subprocess.check_output([
        "git", "ls-files", "-z", "--others", "--exclude-standard", "--",
        "agent", "youtab_runtime", "youtab_agent_cli",
        "plugins/dashboard_auth/runtime_service", "skills/autonomous-ai-agents",
    ])
    if extra:
        raise ValueError("Review local runtime additions before packaging")
    for rel in paths.decode().split("\0"):
        if rel.startswith(("apps/", "web/", "ui-tui/", "packages/", "tests-js/", "native/")):
            continue
        if not _runtime_artifact_path_allowed(rel) and rel != "scripts/youtab/tinyasr.mjs":
            continue
        source = REPO_ROOT / rel
        if not source.exists():
            continue
        name = source.name.lower()
        if (source.resolve() != source or name in _SECRET_NAMES or name.endswith(_SECRET_SUFFIXES)
                or _PRIVATE_KEY_BLOCK.search(source.read_bytes())):
            raise ValueError(f"Unsafe runtime input: {rel}")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for rel in [*_WHATSAPP_BRIDGE_FILES, "youtab_agent_cli/main.py",
                "agent/managed_budget_gate.py", "youtab_agent_cli/worker_pool.py"]:
        if not (dest / rel).is_file():
            raise ValueError(f"Missing runtime input: {rel}")


def archive_module(archive, source, name):
    """Preserve inspectable sources and compile once with the pinned interpreter."""
    data = source.read_bytes()
    archive.writestr(name, data)
    if name.endswith(".py"):
        # PEP 552 checked hashes bind bytecode to its source. Use relative
        # filenames so tracebacks never disclose the build machine's paths.
        code = compile(data, name, "exec", dont_inherit=True)
        header = importlib.util.MAGIC_NUMBER + (3).to_bytes(4, "little")
        archive.writestr(name + "c", header + importlib.util.source_hash(data) + marshal.dumps(code))


def copy_python(dest):
    if sys.version_info[:3] != (3, 11, 15) or sys.maxsize < 2**32 or sys.platform != "win32":
        raise RuntimeError("Standalone pilot requires CPython 3.11.15 Windows x64")
    # uv sync owns this one directory. Never accept the cache root or a
    # caller-selected subdirectory that might contain another environment.
    deps = REPO_ROOT.parents[1] / "tmp/uv-cache/desktop-standalone-x64"
    if deps.resolve() != deps or Path(os.environ.get("YOUTAB_PACK_DEPS", deps)).resolve() != deps:
        raise ValueError("Expected the standalone dependency cache")
    spec = subprocess.check_output([
        "uv", "export", "--locked", "--extra", "all", "--extra", "messaging",
        "--extra", "edge-tts", "--extra", "voice", "--extra", "wake", "--no-dev",
        "--no-emit-project", "--no-header", "--python", sys.executable,
    ], text=True)
    # PyAV now comes from the same hashed lock as the audio tests.
    # Windows still needs the native core missing from sherpa-onnx metadata.
    if not re.search(r"(?m)^av==18[.]1[.]1\s", spec):
        raise ValueError("Review desktop wheel pins after lockfile change")
    spec += "\nsherpa-onnx-core==1.13.4 --hash=sha256:0a6949cf0fd83adb9fbcfdf5c27b8907a57f7b48626db703c7f6037be9b61764\n"
    subprocess.run([
        "uv", "pip", "sync", "--target", str(deps), "--python", sys.executable,
        "--require-hashes", "--only-binary", ":all:", "--strict", "-",
    ], input=spec, text=True, check=True)
    base = Path(sys.executable).parent
    dest.mkdir()
    for name in ("python.exe", "pythonw.exe", "LICENSE.txt", "*.dll"):
        for file in base.glob(name):
            shutil.copyfile(file, dest / file.name)
    # These are host executables, not payload data. Reject substituted tools
    # before running them, even if a build environment variable was changed.
    stage = verified("STAGE", "8a1d769283a12b36873ccb71aa50e08301bc41182882301cd056eb7e7a4e44f4")
    # Zip only source-only packages. Packages using adjacent files or DLLs
    # retain ordinary paths. The signed inventory covers the whole archive.
    (dest / "Lib").mkdir()
    packed = {"encodings", "http", "html", "xml", "xmlrpc", "urllib",
              "asyncio", "concurrent", "logging", "unittest", "json", "re"}
    lib = base / "Lib"
    # Only importable regular packages without native libraries or file-based
    # resources belong here. Leave dist-info, plugins and namespace packages loose.
    archived = ("openai", "httpcore", "httpx", "starlette", "uvicorn",
                "slack_sdk", "slack_bolt", "pyasn1_modules", "pyasn1",
                "telegram", "pygments", "narwhals", "prompt_toolkit",
                "mcp", "oauthlib", "filelock", "fsspec", "fire", "slack",
                "markdown", "pathspec", "acp", "proto", "pydantic_settings",
                "attr", "pyparsing", "requests", "packaging", "click", "wcwidth",
                "requests_oauthlib", "edge_tts", "tenacity", "jwt", "colorama",
                "h11", "idna", "defusedxml", "tzdata")
    with zipfile.ZipFile(dest / "python311.zip", "x", zipfile.ZIP_STORED) as archive:
        for package in archived:
            folder = deps / package
            if not (folder / "__init__.py").is_file() or folder.resolve() != folder:
                raise ValueError(f"Unexpected package layout: {package}")
            for source in sorted(folder.rglob("*")):
                if source.resolve() != source:
                    raise ValueError("Linked archive member")
                # ZoneInfo walks package directories through importlib.resources.
                if package == "tzdata" and source.is_dir() and "__pycache__" not in source.parts:
                    archive.mkdir(source.relative_to(deps).as_posix() + "/")
                if not source.is_file() or "__pycache__" in source.parts:
                    continue
                if source.suffix not in (".py", ".pyi", ".md") and source.name not in ("py.typed", ".keep"):
                    if package != "tzdata" or not (
                        source in (folder / "zones", folder / "zoneinfo" / "leapseconds") or
                        (source.is_relative_to(folder / "zoneinfo") and
                         (source.suffix in (".tab", ".zi") or source.read_bytes().startswith(b"TZif")))
                    ):
                        raise ValueError(f"Review package resource: {source.name}")
                archive_module(archive, source, source.relative_to(deps).as_posix())
        for entry in sorted(lib.iterdir()):
            if entry.name in ("test", "tests", "__pycache__", "site-packages"):
                continue
            if entry.is_symlink() or entry.resolve() != entry:
                raise ValueError("Unexpected linked stdlib input")
            if entry.name in packed:
                for source in sorted(entry.rglob("*")):
                    if source.is_file() and "__pycache__" not in source.parts:
                        if source.suffix != ".py" or source.resolve() != source:
                            raise ValueError(f"Unexpected stdlib package data: {source.name}")
                        archive_module(archive, source, source.relative_to(lib).as_posix())
            elif entry.suffix == ".py" and entry.stem not in ("os", "site", "sysconfig", "platform"):
                archive_module(archive, entry, entry.name)
            elif entry.is_dir():
                subprocess.run([stage, str(entry), str(dest / "Lib" / entry.name), "--stdlib"], check=True)
            else:
                (dest / "Lib").mkdir(exist_ok=True)
                shutil.copyfile(entry, dest / "Lib" / entry.name)
    for folder in ("DLLs", "tcl"):
        subprocess.run([stage, str(base / folder), str(dest / folder), "--stdlib"], check=True)
    site = dest / "Lib/site-packages"
    subprocess.run([stage, str(deps), str(site), "--archived", *archived], check=True)
    # python311._pth isolates child interpreters from PYTHONDONTWRITEBYTECODE.
    # Run before the setuptools and pywin32 .pth imports, even when a tool
    # starts sys.executable without inheriting the guard's -B command line.
    bootstrap = site / "00-youtab-readonly.pth"
    with bootstrap.open("x", encoding="ascii") as stream:
        stream.write("import sys; sys.dont_write_bytecode = True\n")
    if min(site.glob("*.pth")) != bootstrap:
        raise ValueError("Review startup hook order before signing")
    # Reject future wheel layout changes that would reintroduce the affected extension.
    if any((site / "PIL").glob("*imagingmath*")) or (site / "PIL/ImageMath.py").exists():
        raise ValueError("Unsupported ImageMath component in Windows bundle")
    # Require the same entry points regardless of their storage format.
    with zipfile.ZipFile(dest / "python311.zip") as bundle:
        for name in archived:
            if not bundle.read(f"{name}/__init__.pyc"):
                raise ValueError(f"Missing archived {name}")
    for name in ("fastapi", "sklearn", "numpy", "scipy", "av", "sherpa_onnx"):
        if not (site / name / "__init__.py").is_file():
            raise ValueError(f"Missing {name}")
    (dest / "python311._pth").write_text(
        "DLLs\npython311.zip\nLib\n.\n..\nLib\\site-packages\nimport site\n", encoding="ascii")


def copy_work_brain(target):
    """Package the reviewed import closure of the canonical Brain, no portal or server."""
    gateway = REPO_ROOT.parent / "youtab-ai-os/services/gateway"
    modules = """
app/admin/safety_controls/__init__.py
    app/admin/safety_controls/audit_kinds.py
    app/brain/__init__.py
    app/brain/contracts.py
    app/brain/errors.py
    app/brain/identity.py
    app/brain/journal.py
    app/brain/ledger_hashchain.py
    app/brain/memory_link.py
    app/brain/runtime.py
    app/core/limits_policy.py
    app/core/settings.py
    app/db/brain_models.py
    app/db/cognitive_memory_models.py
    app/db/database.py
    app/db/principal_context.py
    app/db/user_models.py
    app/files/__init__.py
    app/files/content_extraction.py
    app/files/delimited_data.py
    app/files/jalali.py
    app/files/sql_data.py
    app/files/work_intent.py
    app/files/work_analytics.py
    app/files/work_snapshot.py
    app/files/reconciliation.py
    app/files/prediction.py
    app/files/predictive_common.py
    app/files/predictive_credit.py
    app/files/predictive_decisions.py
    app/files/predictive_demand.py
    app/files/predictive_detect.py
    app/files/predictive_features.py
    app/files/predictive_labour.py
    app/files/predictive_learning.py
    app/files/predictive_macro.py
    app/files/predictive_regression.py
    app/files/predictive_scenario.py
    app/files/predictive_scoring.py
    app/files/predictive_suite.py
    app/files/predictive_tabular.py
    app/files/predictive_tuned.py
    app/memory/__init__.py
    app/memory/artifacts.py
    app/memory/authority.py
    app/memory/bus.py
    app/memory/compaction.py
    app/memory/config.py
    app/memory/contradiction/__init__.py
    app/memory/contradiction/detector.py
    app/memory/contradiction/models.py
    app/memory/contradiction/recall.py
    app/memory/contradiction/supersession.py
    app/memory/contradiction/types.py
    app/memory/decay_log.py
    app/memory/embedding/__init__.py
    app/memory/embedding/engine.py
    app/memory/embedding/identity.py
    app/memory/embedding/models.py
    app/memory/embedding/persistence.py
    app/memory/embedding/registry.py
    app/memory/embedding/reindex.py
    app/memory/embedding/routing.py
    app/memory/embeddings.py
    app/memory/importance.py
    app/memory/limits.py
    app/memory/lineage.py
    app/memory/models.py
    app/memory/ownership.py
    app/memory/pii.py
    app/memory/recall_filters.py
    app/memory/reflection_link.py
    app/memory/resource_security.py
    app/memory/scoring.py
    app/memory/store.py
    app/memory/tombstone.py
    app/memory/types.py
    app/memory/untrusted_content.py
    app/office/__init__.py
    app/office/capabilities.py
    app/office/contracts.py
    app/office/eligibility.py
    app/office/enums.py
    app/office/errors.py
    app/office/scope.py
    app/youtab_chat/__init__.py
    app/youtab_chat/code_first.py
    app/youtab_chat/code_first_eval.py
    app/youtab_chat/code_first_finance.py
    app/youtab_chat/code_first_verify.py
    app/youtab_chat/limits.py
    app/youtab_chat/schemas.py
    """
    target.mkdir()
    for rel in modules.split():
        src = gateway / rel
        if src.resolve(strict=True) != src or _PRIVATE_KEY_BLOCK.search(src.read_bytes()):
            raise ValueError(f"Unsafe Brain source: {rel}")
        out = target / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
    shutil.copyfile(REPO_ROOT / "apps/desktop/electron/work_calculation.py", target / "work_calculation.py")
    shutil.copyfile(REPO_ROOT / "apps/desktop/electron/work_provider.py", target / "work_provider.py")
    pins = (
        "sqlalchemy==2.0.54 --hash=sha256:1d887fbd5d248e250807bd801e697fc73e3b44866ce5f093dbc90512e75bde25\n"
        "greenlet==3.5.6 --hash=sha256:a6b4ff33f7e011bbaa148238d131c4fd4f8afbab3c104ddfbdb2b12b74ff7016\n"
    )
    subprocess.run(["uv", "pip", "install", "--target", str(target), "--python", sys.executable,
                    "--link-mode", "copy", "--no-deps", "--only-binary", ":all:", "--require-hashes", "-r", "-"],
                   input=pins, text=True, check=True)


def assemble(dest):
    release = REPO_ROOT / "apps/desktop/release"
    if dest not in (release / "win-unpacked/resources/runtime",
                    release / "standalone/win-unpacked/resources/runtime"):
        raise ValueError("Unexpected electron-builder destination")
    dest.mkdir()
    rank = verified("RANK", "32f5b9cbdb1f46d6f99b1fbf762f64e2f5e2b2e37322374bb850f6a905d5ec1c")
    (dest / "native").mkdir()
    shutil.copyfile(rank, dest / "native/tool_rank.dll")
    copy_python(dest / "python")
    copy_work_brain(dest.parent / "work-brain")
    copy_sources(dest)
    node = verified("NODE", "7c93e9d92bf68c07182b471aa187e35ee6cd08ef0f24ab060dfff605fcc1c57c")
    git = verified("GIT", "61c3b2828a05e801c8b0f70abfd6df3d8af8c25dfd117d96aadb28f6f326f391")
    (dest / "node").mkdir()
    with zipfile.ZipFile(node) as archive:
        for name in ("node.exe", "LICENSE"):
            with archive.open("node-v22.22.2-win-x64/" + name) as src:
                with (dest / "node" / name).open("wb") as target:
                    shutil.copyfileobj(src, target)
    # The desktop has no checkout or global npm bin directory. Ship the
    # locked browser CLI on the existing verified Node path with its license.
    browser = REPO_ROOT / "node_modules/agent-browser"
    binary = browser / "bin/agent-browser-win32-x64.exe"
    if binary.resolve() != binary or digest(binary) != "540fc7d8b3ec8dea2f84df605492d5ca0e1921281adf8543dc0326109c851b2a":
        raise ValueError("Unexpected browser helper")
    shutil.copyfile(binary, dest / "node/agent-browser.exe")
    shutil.copyfile(browser / "LICENSE", dest / "node/agent-browser.LICENSE")
    # Ship the portable CPU distribution, with licenses and no weights.
    ollama = verified("OLLAMA", "29af00634c3e9122d0c48bc4973b96b5a1fd62ce359b0a25043c36c522bfc891")
    with zipfile.ZipFile(ollama) as archive:
        for item in archive.infolist():
            path = Path(item.filename)
            if not item.is_dir() and (item.filename == "ollama.exe" or path.parent == Path("lib/ollama")):
                archive.extract(item, dest / "ollama")
    for binary in ("ollama.exe", "lib/ollama/ggml-cpu-x64.dll", "lib/ollama/llama-server.exe"):
        if not (dest / "ollama" / binary).is_file():
            raise ValueError(f"Missing Ollama component {binary}")
    bridge = dest / "scripts/whatsapp-bridge"
    subprocess.run(["npm.cmd", "ci", "--omit=dev", "--ignore-scripts", "--no-audit",
                    "--no-fund", "--workspaces=false"], cwd=bridge, check=True)
    (bridge / "node_modules/.youtab-agent-runtime-pkg-hash").write_text(
        digest(bridge / "package.json")[:16], encoding="ascii")
    extractor = verified("7ZA", "223b873c50380fe9a39f1a22b6abf8d46db506e1c08d08312902f6f3cd1f7ac3")
    # Use the vendor's embeddable distribution, plus the same release's
    # Bash launcher and shell utilities. MinGit ships sh but no bash launcher.
    minimal = verified("MINGIT", "e9a9cad9be796c049d2bf709aadb728d85615011675b8e0c67548bda66f30d28")
    with zipfile.ZipFile(minimal) as archive:
        archive.extractall(dest / "git")
    subprocess.run([extractor, "x", "-aos", "-bso0", "-o" + str(dest / "git"), str(git),
                    "bin/*", "usr/bin/*", "usr/share/licenses/*",
                    "ucrt64/bin/*", "ucrt64/share/licenses/*", "usr/share/perl5/*", "usr/lib/perl5/*"], check=True)
    for name in ("git/bin/bash.exe", "git/usr/bin/bash.exe", "git/cmd/git.exe"):
        if not (dest / name).is_file():
            raise ValueError(f"Missing {name}")


if __name__ == "__main__":
    os.chdir(REPO_ROOT)
    assemble(Path(sys.argv[1]).resolve())
