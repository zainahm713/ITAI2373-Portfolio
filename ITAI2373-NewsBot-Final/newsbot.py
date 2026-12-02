"""NewsBot command line. Omit the query to start a persistent interactive session."""

import argparse
import logging

from src.conversation.query_processor import HELP, NewsBot, Session
from src.conversation.response_generator import format_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*")
    parser.add_argument("--live-translation", action="store_true")
    parser.add_argument("--analyze", metavar="TEXT")
    parser.add_argument("--export-path", default="newsbot_export.json")
    args = parser.parse_args()
    bot = NewsBot(live=args.live_translation)
    session = Session(bot, args.export_path)
    if args.analyze or args.query:
        try:
            print(
                format_answer(
                    bot.analyze(args.analyze)
                    if args.analyze
                    else session.ask(" ".join(args.query))
                )
            )
        except ValueError as exc:
            parser.exit(2, str(exc) + "\n")
        return
    print(HELP + " Type quit to exit.")
    while True:
        try:
            q = input("newsbot> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        try:
            print(format_answer(session.ask(q)))
        except ValueError as exc:
            logging.warning("%s", exc)


if __name__ == "__main__":
    main()
