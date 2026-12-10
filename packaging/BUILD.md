# Portable application builds

This packages the existing P25 Python runner and HTTP server with their interpreter,
native IMBE library, ONNX Runtime and KenLM decoder. It does not use the older TAP-only
C executable. The output is a command-line application in one folder; no Python
installation is needed on the destination computer.

Build on the target operating system and processor. The release workflow builds and
tests Windows x64, Linux x64/ARM64, and macOS Intel/Apple Silicon. The macOS build
requires macOS 14 or later. Native Windows ARM64 is unavailable because the current
decoder requires NumPy 1.x, which has no Windows ARM64 wheel.

## Build

Use Python 3.11 and a C++ compiler. Keep the build and model files on local internal
storage. From the repository root:

```sh
python3.11 -m venv .portable-work/venv
.portable-work/venv/bin/python -m pip install -r packaging/requirements-macos-arm64.lock
git clone --filter=blob:none --sparse https://github.com/TrunkRecorder/trunk-recorder.git .portable-work/trunk-recorder
git -C .portable-work/trunk-recorder sparse-checkout set lib/op25_repeater/lib/imbe_vocoder
git -C .portable-work/trunk-recorder checkout --detach 1aac86c4885949ffa18c013c5936836c98cd90ce
.portable-work/venv/bin/python packaging/launcher.py download-model --model-dir .portable-work/models/base-512d-p25
.portable-work/venv/bin/python packaging/build.py --vocoder-source .portable-work/trunk-recorder --model-dir .portable-work/models/base-512d-p25
```

For another platform, install `packaging/requirements.txt` in its own environment
instead of using the original macOS dependency lock. On Linux and Windows first
install `torch==2.15.0` from `https://download.pytorch.org/whl/cpu` to use its CPU build.
Windows additionally needs Visual Studio's C++ build tools and CMake. The vocoder checkout must be clean and at
the pinned revision. Model downloads are needed once; omitting `--model-dir` from the
build makes a smaller bundle that downloads models on first use.

Outputs are under `dist/`. macOS uses a ZIP created by `ditto` to preserve native
framework symlinks and executable permissions. Windows uses a ZIP; Linux uses a tar.gz. Each contains
`imbe-asr` (`imbe-asr.exe` on Windows), `_internal/`, instructions, dependency notices, corresponding application
and vocoder sources, build information, and checksums. Models are included when
requested. The model files have their own checksums in the build information.

macOS binaries receive PyInstaller's local ad-hoc signature. Windows executables
are unsigned. The builder creates portable folders, not notarized or signed installers.

## GitHub release qualification

`.github/workflows/portable.yml` builds all five targets on native GitHub runners.
It runs source tests, downloads one pinned model revision through
`packaging/prepare_models.py`, builds and extracts the archive, and runs real-model
offline smoke checks and checksum verification before retaining an artifact.
The model assets are included in every release package. Review all five successful
jobs before publishing their exact archives and checksums as a fork pre-release.
The manual workflow accepts an exact `source_ref` so an already-qualified release
commit can be built without changing it. Its `macos-arm64` target uses the macOS26
runner image as an alternative when the normal macOS15 Apple Silicon pool is queued.

## Verify the actual archive

Extract the macOS archive with Finder or `ditto`, into a different directory (including
a path containing spaces), then run the smoke test against the extracted folder:

```sh
ditto -x -k dist/imbe-asr-macos-arm64.zip '.portable-work/relocated bundle'
.portable-work/venv/bin/python packaging/smoke.py --bundle '.portable-work/relocated bundle/imbe-asr-macos-arm64'
```

The smoke check uses generated IMBE frames, the real bundled models, an offline model
setting, a restricted executable search path and a different working directory. It
checks file transcription, folder watching, the HTTP server and invalid inputs.
It verifies packaging and input handling; generated frames do not measure recognition
accuracy on real radio traffic.

Run the existing source checks with:

```sh
.portable-work/venv/bin/python -m unittest discover -s tests -v
```
