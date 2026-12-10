#!/usr/bin/env python3
"""Portable entry point; inference stays in the existing P25 runner and server."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys


def bundle_directory():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def default_model_directory():
    return bundle_directory() / "models" / "base-512d-p25"


def _configure_output():
    # Folder watchers are often launched with redirected output. Flush each
    # completed line on every platform, including frozen Windows executables.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(line_buffering=True, write_through=True)


def _model_options(parser):
    parser.add_argument(
        "--model-dir", type=lambda value: Path(value).expanduser().resolve(),
        default=default_model_directory(), metavar="DIR",
        help="Model directory (default: models/base-512d-p25 beside the launcher)",
    )
    parser.add_argument("--greedy", action="store_true",
                        help="Decode without the language model")


def _port(value):
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("port must be an integer") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def make_parser():
    parser = argparse.ArgumentParser(
        prog="imbe-asr",
        description="Transcribe unencrypted P25 Phase 1 MBE and DVCF recordings.",
        epilog="Models download on first use. Use --model-dir with any command to choose their location.",
    )
    parser.add_argument("--version", action="version", version="imbe-asr portable")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    transcribe = commands.add_parser("transcribe", help="Transcribe files or watch a folder")
    transcribe.add_argument("files", nargs="*", metavar="FILE",
                            help=".mbe, .dvcf or prepared .npz files")
    transcribe.add_argument("--watch", metavar="DIR", type=lambda value: Path(value).expanduser().resolve(),
                            help="Watch a folder for new .mbe and .dvcf files")
    _model_options(transcribe)

    serve = commands.add_parser("serve", help="Run the OpenAI-compatible HTTP server")
    serve.add_argument("--host", default="127.0.0.1", help="Listen address (default: 127.0.0.1)")
    serve.add_argument("--port", type=_port, default=8000, help="Listen port (default: 8000)")
    _model_options(serve)

    download = commands.add_parser("download-model", help="Download model files for later offline use")
    _model_options(download)
    return parser


@contextmanager
def _arguments(arguments):
    previous = sys.argv
    sys.argv = arguments
    try:
        yield
    finally:
        sys.argv = previous


def _transcribe(args):
    from scripts import transcribe_p25

    arguments = ["imbe-asr", "--model-dir", str(args.model_dir)]
    if args.greedy:
        arguments.append("--greedy")
    if args.watch:
        arguments.extend(["--watch", str(args.watch)])
    if args.files:
        arguments.append("--")
    arguments.extend(args.files)
    with _arguments(arguments):
        transcribe_p25.main()


def _download_model(args):
    from scripts import transcribe_p25

    transcribe_p25.download_model(str(args.model_dir), greedy=args.greedy)


def _serve(args):
    from scripts import transcribe_p25

    _download_model(args)
    os.environ["IMBE_ASR_CHECKPOINT"] = str(args.model_dir / transcribe_p25.MODEL_FILE)
    os.environ["IMBE_ASR_STATS"] = str(args.model_dir / transcribe_p25.STATS_FILE)
    os.environ["IMBE_ASR_DEVICE"] = "cpu"
    if args.greedy:
        os.environ.pop("IMBE_ASR_LM_PATH", None)
        os.environ.pop("IMBE_ASR_UNIGRAMS_PATH", None)
    else:
        os.environ["IMBE_ASR_LM_PATH"] = str(args.model_dir / transcribe_p25.LM_FILE)
        os.environ["IMBE_ASR_UNIGRAMS_PATH"] = str(args.model_dir / transcribe_p25.UNIGRAMS_FILE)
        os.environ.setdefault("IMBE_ASR_LM_ALPHA", str(transcribe_p25.LM_ALPHA))
        os.environ.setdefault("IMBE_ASR_LM_BETA", str(transcribe_p25.LM_BETA))
        os.environ.setdefault("IMBE_ASR_BEAM_WIDTH", str(transcribe_p25.BEAM_WIDTH))

    import uvicorn
    from server.app import app

    uvicorn.run(app, host=args.host, port=args.port, reload=False, workers=1)


def main(argv=None):
    _configure_output()
    arguments = list(sys.argv[1:] if argv is None else argv)
    commands = {"transcribe", "serve", "download-model"}
    if arguments and arguments[0] not in commands | {"-h", "--help", "--version"}:
        arguments.insert(0, "transcribe")
    parser = make_parser()
    args = parser.parse_args(arguments)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "transcribe":
        if not args.files and not args.watch:
            parser.error("provide at least one recording or --watch DIR")
        if args.watch and not args.watch.is_dir():
            parser.error("watch folder does not exist: %s" % args.watch)
        for filename in args.files:
            if not Path(filename).is_file():
                parser.error("recording does not exist: %s" % filename)

    # Running this file from a checkout must work from any current directory.
    if not getattr(sys, "frozen", False):
        sys.path.insert(0, str(bundle_directory()))
    try:
        if args.command == "transcribe":
            _transcribe(args)
        elif args.command == "serve":
            _serve(args)
        else:
            _download_model(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print("imbe-asr: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
