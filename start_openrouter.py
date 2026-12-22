"""One-session Windows launcher. Never write the key to a file or command line."""

import os
import subprocess
import webbrowser
from tkinter import BooleanVar, Tk, ttk

from check_retrieval import run_checks
from retrieval import ROOT, RetrievalError, build_index, get_settings, safe_message


def prompt():
    window = Tk()
    window.title("Mudita Meraki   |   Stage 4")
    window.resizable(False, False)
    box = ttk.Frame(window, padding=24)
    box.pack()
    ttk.Label(box, text="Start with OpenRouter", font=("Segoe UI", 15, "bold")).pack(anchor="w")
    ttk.Label(box, text="Paste your OpenRouter API key below. It is used for this session only.").pack(
        anchor="w", pady=(12, 6)
    )
    entry = ttk.Entry(box, show="*", width=68)
    entry.pack(fill="x")
    entry.focus_set()
    status = ttk.Label(box, text="Use Ctrl+V to paste. No changes to .env are needed.")
    status.pack(anchor="w", pady=(4, 14))
    checks = BooleanVar(value=False)
    ttk.Checkbutton(box, text="Optional: run the three Stage 2 retrieval checks first", variable=checks).pack(anchor="w")
    ttk.Label(box, text="Search and answers use OpenRouter credits. An unchanged index is reused.").pack(
        anchor="w", pady=(4, 16)
    )
    result = None

    def start(*_):
        nonlocal result
        key = entry.get().strip()
        if not key.startswith("sk-or-") or any(char.isspace() for char in key):
            status.configure(text="Paste just the OpenRouter key starting with sk-or-.", foreground="firebrick")
            return
        result = key, checks.get()
        window.destroy()

    actions = ttk.Frame(box)
    actions.pack(fill="x")
    ttk.Button(actions, text="OpenRouter Keys", command=lambda: webbrowser.open(
        "https://openrouter.ai/settings/keys"
    )).pack(side="left")
    ttk.Button(actions, text="Start", command=start).pack(side="right")
    ttk.Button(actions, text="Cancel", command=window.destroy).pack(side="right", padx=8)
    window.bind("<Return>", start)
    window.bind("<Escape>", lambda _: window.destroy())
    window.mainloop()
    return result


def main():
    result = prompt()
    if result is None:
        return 0
    key, check = result
    os.environ["OPENROUTER_API_KEY"] = key
    config = get_settings()
    if config.provider != "openrouter":
        raise RetrievalError("Set EMBEDDING_PROVIDER=openrouter in .env and try again.")
    print("Preparing the demo index with OpenRouter...", flush=True)
    print(build_index(config), flush=True)
    if check:
        run_checks()
    print("Opening Streamlit. Keep this window open while using the app.", flush=True)
    return subprocess.call(["cmd.exe", "/d", "/c", "run_app.bat"], cwd=ROOT)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        raise SystemExit(safe_message(error)) from None
