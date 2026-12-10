#!/usr/bin/env python3
"""Build a one-folder application for the current operating system and architecture."""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
VOCODER_REVISION = "1aac86c4885949ffa18c013c5936836c98cd90ce"
MODEL_FILES = ("model_int8.onnx", "stats.npz", "lm/3gram.bin", "lm/unigrams.txt")


def run(args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_vocoder(native, library, system, work):
    sources = sorted(native.glob("*.cc")) + [ROOT / "vocoder/imbe_capi.cpp"]
    if system == "Windows":
        # CMake locates the installed Visual Studio toolchain without requiring
        # a developer command prompt. Keep the ctypes library name on every OS.
        architecture = platform.machine().lower()
        if architecture not in {"amd64", "x86_64"}:
            raise RuntimeError("The Windows vocoder build currently requires x64 Python.")
        project = work / "vocoder-project"
        project.mkdir(parents=True, exist_ok=True)
        # The legacy C typedefs define true/false as macros. Load their guarded
        # declarations once, then use C++ keywords before MSVC's STL headers.
        compatibility = project / "windows_compat.h"
        compatibility.write_text('#include "typedef.h"\n#undef false\n#undef true\n', encoding="utf-8")
        (project / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\n"
            "project(imbe_portable LANGUAGES CXX)\n"
            "set(CMAKE_CXX_STANDARD 11)\n"
            "set(CMAKE_CXX_STANDARD_REQUIRED ON)\n"
            "set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)\n"
            "add_library(imbe SHARED\n" +
            "\n".join('  "%s"' % path.as_posix() for path in sources) + "\n)\n"
            'target_include_directories(imbe PRIVATE "%s")\n' % native.as_posix() +
            "target_compile_definitions(imbe PRIVATE _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)\n"
            'target_compile_options(imbe PRIVATE "/FI%s")\n' % compatibility.as_posix() +
            'set_target_properties(imbe PROPERTIES PREFIX "" OUTPUT_NAME "libimbe" SUFFIX ".so")\n',
            encoding="utf-8")
        output = work / "vocoder-build"
        run(["cmake", "-S", project, "-B", output, "-A", "x64"])
        run(["cmake", "--build", output, "--config", "Release", "--parallel"])
        shutil.copy2(output / "Release/libimbe.so", library)
    else:
        compiler = os.environ.get("CXX", "c++")
        run([compiler, "-O2", "-fPIC", "-std=c++11", "-I" + str(native),
             *(["-mmacosx-version-min=14.0"] if system == "Darwin" else []),
             "-dynamiclib" if system == "Darwin" else "-shared",
             "-o", library, *sources, "-lm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocoder-source", required=True, type=Path,
                        help="trunk-recorder checkout at the pinned VOCODER_REVISION")
    parser.add_argument("--model-dir", type=Path,
                        help="Include the four downloaded P25 ONNX/LM assets for offline use")
    args = parser.parse_args()
    system = platform.system()
    if system not in ("Darwin", "Linux", "Windows"):
        parser.error("This build supports macOS, Linux and Windows.")
    source = args.vocoder_source.expanduser().resolve()
    if git("rev-parse", "HEAD", cwd=source) != VOCODER_REVISION:
        parser.error("Use trunk-recorder revision %s" % VOCODER_REVISION)
    if git("status", "--porcelain", cwd=source):
        parser.error("The vocoder checkout has local changes; use a clean source checkout.")
    native = source / "lib/op25_repeater/lib/imbe_vocoder"
    if not (native / "imbe_vocoder.cc").is_file():
        parser.error("Vocoder sources are missing; include lib/op25_repeater/lib/imbe_vocoder in the checkout.")
    if args.model_dir:
        args.model_dir = args.model_dir.expanduser().resolve()
        for name in MODEL_FILES:
            if not (args.model_dir / name).is_file():
                parser.error("Missing model asset: %s" % (args.model_dir / name))

    # Explicit native inputs avoid a host-specific sibling checkout or an unpinned download.
    library = ROOT / "vocoder/libimbe.so"
    work = ROOT / ".portable-work/build"
    work.mkdir(parents=True, exist_ok=True)
    build_vocoder(native, library, system, work)

    os_name = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}[system]
    architecture = platform.machine().lower()
    architecture = {"amd64": "x86_64", "aarch64": "arm64"}.get(architecture, architecture)
    name = "imbe-asr-%s-%s" % (os_name, architecture)
    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
         "--name", name, "--distpath", ROOT / "dist", "--workpath", work / "analysis",
         "--specpath", work, "--paths", ROOT,
         "--add-binary", str(library) + os.pathsep + "vocoder",
         "--collect-all", "onnxruntime", "--collect-all", "pyctcdecode",
         "--collect-submodules", "uvicorn", "--hidden-import", "kenlm",
         "--hidden-import", "python_multipart", "--hidden-import", "multipart",
         "--copy-metadata", "torch", "--copy-metadata", "pyctcdecode",
         "--copy-metadata", "onnxruntime", "--copy-metadata", "huggingface_hub",
         ROOT / "packaging/launcher.py"])
    bundle = ROOT / "dist" / name
    executable_suffix = ".exe" if system == "Windows" else ""
    (bundle / (name + executable_suffix)).rename(bundle / ("imbe-asr" + executable_suffix))
    shutil.copy2(ROOT / "packaging/README.txt", bundle / "README.txt")

    licenses = bundle / "third-party"
    licenses.mkdir()
    dependencies = {}
    for distribution in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        package = distribution.metadata["Name"]
        dependencies[package] = distribution.version
        destination = licenses / package
        destination.mkdir()
        (destination / "METADATA.txt").write_text(distribution.read_text("METADATA") or "", encoding="utf-8")
        for item in distribution.files or []:
            if any(word in item.name.lower() for word in ("license", "copying", "notice")):
                origin = Path(distribution.locate_file(item))
                if origin.is_file():
                    # Keep paths inside the notice directory, even for wheel .data entries.
                    target = destination.joinpath(*[p for p in item.parts if p not in ("..", ".")])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(origin, target)
    for filename in ("LICENSE.txt", "LICENSE"):
        for parent in (Path(sys.base_prefix), Path(sys.base_prefix) / "lib/python3.11",
                       Path(sys.base_prefix) / "Lib"):
            candidate = parent / filename
            if candidate.is_file():
                shutil.copy2(candidate, licenses / "CPython-LICENSE.txt")
    (bundle / "requirements-installed.txt").write_text(
        "\n".join("%s==%s" % item for item in dependencies.items()) + "\n", encoding="utf-8")

    # Ship corresponding native sources and our application sources with the bundle.
    with zipfile.ZipFile(bundle / "sources.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        files = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        ).decode().split("\0")
        for filename in files:
            path = ROOT / filename
            if filename and path.is_file():
                archive.write(path, "imbe-asr/" + filename)
        for path in sorted(native.rglob("*")):
            if path.is_file():
                archive.write(path, "trunk-recorder/imbe_vocoder/" + str(path.relative_to(native)))
        for path in source.iterdir():
            if path.is_file() and any(t in path.name.lower() for t in ("license", "copying", "notice")):
                archive.write(path, "trunk-recorder/" + path.name)

    model_hashes = {}
    if args.model_dir:
        model_target = bundle / "models/base-512d-p25"
        for filename in MODEL_FILES:
            target = model_target / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.model_dir / filename, target)
            model_hashes[filename] = sha256(target)
        for filename in ("README.md", "MODEL-PROVENANCE.json"):
            if (args.model_dir / filename).is_file():
                shutil.copy2(args.model_dir / filename, model_target / filename)
    manifest = {
        "application": "imbe-asr portable", "source_revision": git("rev-parse", "HEAD"),
        "source_dirty": bool(git("status", "--porcelain")),
        "platform": platform.platform(), "architecture": platform.machine(),
        "python": platform.python_version(), "vocoder_repository": "https://github.com/TrunkRecorder/trunk-recorder",
        "minimum_macos": "14.0" if system == "Darwin" else None,
        "vocoder_revision": VOCODER_REVISION, "dependencies": dependencies,
        "model_repository": "trunk-reporter/imbe-asr-base-512d-p25", "model_files": model_hashes,
    }
    (bundle / "BUILD-INFO.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Record checksums for the entire extracted tree, including models and native dependencies.
    paths = sorted(path for path in bundle.rglob("*") if path.is_file())
    (bundle / "SHA256SUMS").write_text("".join(
        "%s  %s\n" % (sha256(path), path.relative_to(bundle)) for path in paths), encoding="utf-8")
    if system == "Darwin":
        # Preserve framework symlinks and executable modes in the macOS archive.
        output = ROOT / "dist" / (name + ".zip")
        if output.exists():
            output.unlink()
        run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", bundle, output])
    elif system == "Windows":
        output = Path(shutil.make_archive(str(ROOT / "dist" / name), "zip", ROOT / "dist", name))
    else:
        output = Path(shutil.make_archive(str(ROOT / "dist" / name), "gztar", ROOT / "dist", name))
    Path(str(output) + ".sha256").write_text("%s  %s\n" % (sha256(output), output.name), encoding="utf-8")
    print("Portable bundle: %s" % output)


if __name__ == "__main__":
    main()
