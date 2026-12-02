"""Command-line entry points for OpenSilence."""

import argparse
import json
import shutil
import sys
import wave
import zipfile
from pathlib import Path

from . import librevna
from .acoustic import inspect_wav
from .demo import generate_ctc_demo, generate_demo
from .protocol import compare_sweeps, inspect_recording, read_recording
from .recognition import CommandModel, evaluate_commands, fit_commands, load_split


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def split_argument(parser, default="speaker"):
    parser.add_argument("--split-by", choices=("speaker", "session"), default=default)


def build_parser():
    parser = argparse.ArgumentParser(description="OpenSilence silent-speech research tools")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="generate and evaluate synthetic fixtures")
    demo.add_argument("output", type=Path)
    ctc_demo = commands.add_parser("demo-ctc", help="generate synthetic sequence fixtures")
    ctc_demo.add_argument("output", type=Path)
    inspect = commands.add_parser("inspect", help="validate and summarize a recording")
    inspect.add_argument("recording", type=Path)
    replay = commands.add_parser("replay", help="validate and stream a recording to stdout")
    replay.add_argument("recording", type=Path)
    compare = commands.add_parser("bench-compare", help="compare two stationary RF control takes")
    compare.add_argument("reference", type=Path)
    compare.add_argument("changed", type=Path)
    acoustic = commands.add_parser("acoustic-probe", help="measure ultrasonic band power in PCM WAV")
    acoustic.add_argument("recording", type=Path)
    acoustic.add_argument("--channel", type=int, default=0)

    capture = commands.add_parser("capture-librevna", help="record one prompted LibreVNA take")
    capture.add_argument("output", type=Path)
    capture.add_argument("--host", default="127.0.0.1")
    capture.add_argument("--port", type=int, required=True)
    capture.add_argument("--points", type=int, required=True)
    capture.add_argument("--channel", dest="channels", action="append")
    capture.add_argument("--duration", type=float, default=2.0)
    capture.add_argument("--timeout", type=float, default=5.0)
    capture.add_argument("--speaker", required=True)
    capture.add_argument("--session", required=True)
    capture.add_argument("--prompt", required=True)
    capture.add_argument("--articulation", choices=("silent", "vocalized", "control"), required=True)

    benchmark = commands.add_parser("benchmark", help="evaluate closed-vocabulary commands")
    benchmark.add_argument("train", type=Path)
    benchmark.add_argument("test", type=Path)
    split_argument(benchmark)
    command_fit = commands.add_parser("command-fit", help="save a closed-vocabulary model")
    command_fit.add_argument("train", type=Path)
    command_fit.add_argument("model", type=Path)
    command_predict = commands.add_parser("command-predict", help="classify one bounded take")
    command_predict.add_argument("model", type=Path)
    command_predict.add_argument("recording", type=Path)

    dresden = commands.add_parser("benchmark-dresden", help="evaluate the TU Dresden radar corpus")
    dresden.add_argument("archive", type=Path)
    split_argument(dresden, "session")
    mouthing = commands.add_parser("benchmark-mouthing", help="evaluate the Somach mouthing EMG data")
    mouthing.add_argument("archive", type=Path)

    fit = commands.add_parser("ctc-fit", help="train a CPU character-CTC model")
    fit.add_argument("train", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--epochs", type=int, default=20)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--batch-size", type=int, default=16)
    assess = commands.add_parser("ctc-evaluate", help="score a CTC model on a held-out split")
    assess.add_argument("checkpoint", type=Path)
    assess.add_argument("test", type=Path)
    split_argument(assess)
    assess.add_argument("--require-unseen-text", action="store_true")
    predict = commands.add_parser("ctc-predict", help="decode one recording with a CTC model")
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("recording", type=Path)
    return parser


def run(args):
    match args.command:
        case "demo":
            generate_demo(args.output)
            emit(evaluate_commands(load_split(args.output / "train"),
                                   load_split(args.output / "test"), "speaker"))
        case "inspect":
            emit(inspect_recording(read_recording(args.recording)))
        case "demo-ctc":
            generate_ctc_demo(args.output)
            emit({"source": "synthetic-ctc", "output": str(args.output)})
        case "replay":
            read_recording(args.recording)
            with args.recording.open(encoding="utf-8") as recording:
                shutil.copyfileobj(recording, sys.stdout)
        case "bench-compare":
            emit(compare_sweeps(read_recording(args.reference), read_recording(args.changed)))
        case "acoustic-probe":
            emit(inspect_wav(args.recording, args.channel))
        case "capture-librevna":
            librevna.capture(
                args.output, host=args.host, port=args.port, points=args.points,
                channels=args.channels or ["S21"], duration=args.duration, speaker=args.speaker,
                session=args.session, prompt=args.prompt, timeout=args.timeout,
                articulation=args.articulation,
            )
            emit(inspect_recording(read_recording(args.output)))
        case "benchmark":
            emit(evaluate_commands(load_split(args.train), load_split(args.test), args.split_by))
        case "command-fit":
            train = load_split(args.train)
            model = fit_commands(train)
            model.save(args.model)
            emit({"train": len(train), "classes": list(model.labels), "model": str(args.model)})
        case "command-predict":
            emit(CommandModel.load(args.model).predict(read_recording(args.recording)))
        case "benchmark-dresden":
            from .dresden import benchmark_archive
            emit(benchmark_archive(args.archive, args.split_by))
        case "benchmark-mouthing":
            from .mouthing import benchmark_archive
            emit(benchmark_archive(args.archive))
        case "ctc-fit" | "ctc-evaluate" | "ctc-predict":
            try:
                from . import ctc
            except ModuleNotFoundError as exc:
                if exc.name != "torch":
                    raise
                raise ValueError("install OpenSilence with the [ctc] extra") from exc
            if args.command == "ctc-fit":
                emit(ctc.fit(load_split(args.train), args.checkpoint, args.epochs,
                             args.seed, args.batch_size))
            elif args.command == "ctc-evaluate":
                emit(ctc.evaluate(args.checkpoint, load_split(args.test),
                                  args.split_by, args.require_unseen_text))
            else:
                prediction = next(ctc.predictions(args.checkpoint, [read_recording(args.recording)]))
                emit({"prediction": prediction})


def main():
    parser = build_parser()
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, EOFError, wave.Error, zipfile.BadZipFile) as exc:
        parser.exit(2, f"opensilence: {exc}\n")
    except KeyboardInterrupt:
        print("opensilence: interrupted", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
