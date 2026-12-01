import argparse
import json
from pathlib import Path
from .config import Config
from .pipeline import process_batch, environment
from .storage import Store
from .checklist import analyze


def main():
    parser = argparse.ArgumentParser(description="Call Closure Auditor - local call review")
    parser.add_argument("--runtime", default=Config().runtime)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("process", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--model", default=Config().model)
        p.add_argument("--vad", choices=["silero", "energy"], default="silero")
        p.add_argument("--closing-fraction", type=float, default=.3)
        if command == "process":
            p.add_argument("files", nargs="+")
            p.add_argument("--no-enhancement", action="store_true")
            p.add_argument("--enhancement",action="store_true",help="Enable optional noise reduction")
            p.add_argument("--output")
        else:
            p.add_argument("manifest")
            p.add_argument("--split", choices=["development", "validation", "test"], default="test")
            p.add_argument("--output")
    sub.add_parser("list")
    sub.add_parser("doctor")
    for command in ("get", "delete"):
        p = sub.add_parser(command); p.add_argument("call_id")
        if command == "delete": p.add_argument("--confirm", action="store_true")
    demo = sub.add_parser("checklist"); demo.add_argument("segments_json")
    args = parser.parse_args()
    if args.command == "doctor":
        result = environment()
    elif args.command in {"process", "evaluate"}:
        config = Config(runtime=args.runtime, model=args.model, vad_method=args.vad,
                        closing_fraction=args.closing_fraction,
                        enhancement=getattr(args,"enhancement",False) and not getattr(args,"no_enhancement",False))
        if args.command == "process":
            result = process_batch(args.files, config)
            if args.output:
                Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        else:
            from .evaluation import run_evaluation
            raw=json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            if raw.get("schema_version")==2:
                from .dataset import evaluate
                result=evaluate(args.split,config,args.manifest,args.output)
            else:
                result = run_evaluation(args.manifest, config, args.output or "runtime/evaluation", args.split)
    elif args.command == "checklist":
        raw = json.loads(Path(args.segments_json).read_text(encoding="utf-8"))
        result = analyze(raw["segments"] if isinstance(raw, dict) else raw, 1)
    else:
        store = Store(args.runtime)
        if args.command == "list": result = store.list_calls()
        elif args.command == "get":
            result = store.get(args.call_id)
            if result is None: parser.exit(2, "Call not found.\n")
        else:
            if not args.confirm: parser.error("Deletion requires --confirm")
            result = {"deleted": store.delete(args.call_id)}
    print(json.dumps(result, indent=2))
    if args.command == "process" and any(r["status"] == "failed" for r in result["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
