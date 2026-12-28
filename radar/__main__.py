"""python -m radar follow|unfollow|sync|serve|app|install|check|model|llm"""
import argparse
import os
import sys
from pathlib import Path

from . import arxiv, embed, launch, llm, web
from .describe import describe
from .store import Store
from .sync import lock, since_date, sync

DEFAULT_DB = Path(__file__).resolve().parent.parent / "radar.db"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="radar")
    ap.add_argument("--db", default=os.environ.get("RADAR_DB", DEFAULT_DB), help="default: $RADAR_DB or radar.db")
    ap.add_argument("--model-dir", help="default: $RADAR_MODEL_DIR or research/data/models/bge")
    sub = ap.add_subparsers(dest="command", required=True)
    follow = sub.add_parser("follow", help="follow an arXiv category")
    follow.add_argument("category")
    follow.add_argument("--since", type=since_date, default="90d", help="90d or YYYY-MM-DD")
    sub.add_parser("unfollow", help="delete a category's papers").add_argument("category")
    sub.add_parser("sync", help="fetch, embed and place new papers")
    serve = sub.add_parser("serve", help="the web page, on 127.0.0.1 only")
    serve.add_argument("--port", type=int, default=8765)
    for name, text in (("app", "open the app window, starting the server if needed"),
                       ("install", "add a desktop launcher (Linux)")):
        sub.add_parser(name, help=text).add_argument("--port", type=int, default=8765)
    sub.add_parser("check", help="verify the database")
    sub.add_parser("model", help="download the embedding model if absent")
    ask = sub.add_parser("llm", help="run the local model for Ask")
    ask.add_argument("--port", type=int, default=8766)
    ask.add_argument("--model", choices=llm.MODELS, default=llm.MODEL, help="qwen3-4b is the benchmark's")
    args = ap.parse_args(argv)
    try:
        if args.command == "model":
            directory = embed.model_dir(args.model_dir)
            embed.download(directory)
            print(f"model in {directory}")
            return 0
        if args.command == "llm":
            llm.run(args.port, args.model)
            return 0
        if args.command == "app":
            launch.app(args.db, args.port, args.model_dir)
            return 0
        if args.command == "install":
            embed.download(embed.model_dir(args.model_dir))     # the app itself never needs a terminal
            print(f"installed {launch.install(args.db, args.port, args.model_dir)}")
            return 0
        store = Store(args.db)
        if args.command == "follow":
            store.follow(arxiv.check_category(args.category), args.since)
            print("followed: " + ", ".join(f"{c} since {s}" for c, s, _ in store.followed()))
        elif args.command == "unfollow":
            with lock(args.db):
                if args.category not in [c for c, _, _ in store.followed()]:
                    raise ValueError(f"not followed: {args.category!r}")
                print(f"deleted {store.unfollow(store.load_map(), args.category)} papers")
                describe(store)
        elif args.command == "sync":
            done = sync(store, args.db, embed.Embedder(args.model_dir))
            print(", ".join(f"{n} {k}" for k, n in done.items()))
        elif args.command == "serve":
            web.serve(args.db, embed.Embedder(args.model_dir), args.port)
        else:
            store.check(complete=not store.unplaced_fetch())
            if store.replay() != store.current():
                raise ValueError("history does not replay to the current map")
            print("ok")
    except (OSError, ValueError, RuntimeError) as e:
        print(f"radar: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
