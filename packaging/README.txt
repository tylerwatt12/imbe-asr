IMBE-ASR portable bundle
========================

Extract the whole archive into a writable folder. Keep imbe-asr and its
_internal folder together. Python does not need to be installed separately.
This is a command-line application: open Terminal in the extracted folder.
On Windows use PowerShell and .\imbe-asr.exe in place of ./imbe-asr below.
The Apple Silicon build requires macOS 14 or later; see BUILD-INFO.json for
the actual build/test platform.

Transcribe a recording:
  ./imbe-asr transcribe /path/to/call.mbe

Watch a folder for new recordings (Ctrl+C stops):
  ./imbe-asr transcribe --watch /path/to/recordings

Run the HTTP server on this computer:
  ./imbe-asr serve

The server listens at http://127.0.0.1:8000. GET /health reports its status.
POST a file named call.mbe or call.dvcf as the multipart field "file" to
/v1/audio/transcriptions. --host and --port select another listen address.

Model files download from Hugging Face on first use, into
models/base-512d-p25 beside the executable. Allow time for this first download.
The default P25 model and language model require about 560 MB. Choose another
writable location with --model-dir /path/to/models on any command.

Prepare for offline use:
  ./imbe-asr download-model

After that command completes, copy the entire bundle, including models, to
the offline computer. If using --model-dir, copy that directory too and pass
the option there. --greedy omits the language model and uses greedy decoding;
use the same flag when downloading and running if choosing this mode.

Supported inputs are unencrypted P25 Phase 1 IMBE .mbe calls and SymbolStream
.dvcf files. AMBE/AMBE+2 and encrypted calls are unsupported. The watcher
processes only files created after it starts and retries incomplete MBE JSON
after the file changes. Watch final .mbe files, not temporary .tmp files.

The bundle uses the existing fork's transcription and server implementations.
It does not improve recognition accuracy. Check the included build information
for the target platform and source revision; an executable built for one
operating system or processor cannot be used on another.

More options:
  ./imbe-asr --help
  ./imbe-asr transcribe --help
  ./imbe-asr serve --help

Source and model references:
  https://github.com/tylerwatt12/imbe-asr/releases
  https://github.com/tylerwatt12/imbe-asr/tree/codex/sdrtrunk-mbe-input
  https://huggingface.co/trunk-reporter/imbe-asr-base-512d-p25
