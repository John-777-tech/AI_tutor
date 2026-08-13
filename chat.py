"""Interactive command-line tutor for one tick at a time."""

import argparse
from pathlib import Path

from tutor import GeminiTutor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", choices=["v0", "v3"], default="v3")
    parser.add_argument("--ticks-dir", type=Path, default=Path("ticks"))
    parser.add_argument(
        "--catalog", type=Path, default=Path("ticks.example.json")
    )
    parser.add_argument("--tick", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    tutor = GeminiTutor(
        ticks_dir=args.ticks_dir,
        catalog_path=args.catalog,
        prompt_version=args.prompt,
    )
    chat, title = tutor.create_chat(args.tick)
    print(f"Current tick: {args.tick} - {title}")
    print("Enter /reset to start a new conversation or /exit to quit.")

    while True:
        try:
            message = input("\nStudent: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            return
        if not message:
            continue
        if message.lower() == "/exit":
            print("Session ended.")
            return
        if message.lower() == "/reset":
            chat, _ = tutor.create_chat(args.tick)
            print("New conversation started.")
            continue
        response = chat.send_message(message)
        print(f"\nTutor: {response.text or ''}")


if __name__ == "__main__":
    main()

