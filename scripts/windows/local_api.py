"""Windows-only localhost API launcher. Never pass a secret on the command line."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import secrets
import sys
import threading

import pywintypes
import win32api
import win32cred
import win32event
from argon2 import PasswordHasher

ROOT = Path(__file__).resolve().parents[2]
TARGET = "Bayan/LocalAPI/v1"
STOP_EVENT = r"Local\Bayan.LocalAPI.8000.Stop"


def read_settings() -> dict:
    try:
        entry = win32cred.CredRead(TARGET, win32cred.CRED_TYPE_GENERIC)
    except pywintypes.error as exc:
        if exc.winerror == 1168:  # no saved entry
            return {}
        raise
    return json.loads(entry["CredentialBlob"].decode("utf-16-le"))


def save_settings(settings: dict) -> None:
    win32cred.CredWrite({
        "Type": win32cred.CRED_TYPE_GENERIC,
        "TargetName": TARGET,
        "UserName": "Bayan",
        "CredentialBlob": json.dumps(settings),
        "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE,
    }, 0)


def configure(settings: dict) -> None:
    import tkinter as tk
    from tkinter import messagebox, ttk

    window = tk.Tk()
    window.title("Bayān  ·  Local API setup")
    window.resizable(False, False)
    form = ttk.Frame(window, padding=22)
    form.pack()
    ttk.Label(form, text="Local studio sign-in", font=("Segoe UI", 13, "bold")).grid(
        row=0, columnspan=2, sticky="w")
    ttk.Label(form, text="Create a dedicated password. Leave saved fields blank to keep them."
              ).grid(row=1, columnspan=2, pady=(4, 12), sticky="w")

    def field(row: int, title: str, masked: bool = True):
        ttk.Label(form, text=title).grid(row=row, column=0, sticky="w", padx=(0, 15))
        entry = ttk.Entry(form, width=38, show="*" if masked else "")
        entry.grid(row=row, column=1, pady=5)
        return entry

    password = field(2, "Studio password")
    repeat = field(3, "Repeat password")
    ttk.Label(form, text="DeepL translation", font=("Segoe UI", 12, "bold")
              ).grid(row=4, columnspan=2, sticky="w", pady=(14, 6))
    deepl = field(5, "DeepL API key")
    pro = tk.BooleanVar(value=settings.get("pro", False))
    ttk.Checkbutton(form, text="Use DeepL API Pro endpoint", variable=pro).grid(
        row=6, column=1, sticky="w")
    ttk.Label(form, text="Windows Credential Manager stores the API key and a password hash.\n"
              "DeepL receives text for translation. Speech recognition runs locally."
              ).grid(row=9, columnspan=2, sticky="w", pady=(12, 14))

    def save():
        new = settings.copy()
        if password.get() != repeat.get():
            return messagebox.showerror("Bayān", "The passwords do not match.")
        if password.get() or not new.get("hash"):
            if not 12 <= len(password.get()) <= 256:
                return messagebox.showerror("Bayān", "Use a password of 12 to 256 characters.")
            new["hash"] = PasswordHasher().hash(password.get())
            new["session"] = secrets.token_urlsafe(48)
        value = deepl.get().strip()
        if value:
            if not value.isascii() or not value.isprintable() or " " in value or len(value) > 512:
                return messagebox.showerror("Bayān", "Check the API key for invalid characters or length.")
            new["deepl"] = value
        new["pro"] = pro.get()
        try:
            save_settings(new)
        except (pywintypes.error, ValueError):
            return messagebox.showerror("Bayān", "Windows could not save the settings.")
        window.destroy()

    ttk.Button(form, text="Cancel", command=window.destroy).grid(row=10, column=0, sticky="w")
    ttk.Button(form, text="Save locally", command=save).grid(row=10, column=1, sticky="e")
    password.focus_set()
    window.mainloop()


def load_api_environment(settings: dict) -> None:
    if not settings.get("hash") or not settings.get("session"):
        raise SystemExit("Run local_api.py setup first.")
    os.environ.update(
        ADMIN_PASSWORD_HASH=settings["hash"], ADMIN_PASSWORD="",
        SESSION_SECRET=settings["session"],
        PYTHON_DOTENV_DISABLED="1", VENUE_LAN_URL="http://127.0.0.1:8000",
        DEEPL_API_KEY=settings.get("deepl", ""),
        DEEPL_API_URL="https://api.deepl.com" if settings.get("pro") else "https://api-free.deepl.com",
        MICROSOFT_TRANSLATOR_KEY="", MICROSOFT_TRANSLATOR_REGION="",
        GOOGLE_TRANSLATE_API_KEY="", LIBRETRANSLATE_URL="", SMARTCAT_API_KEY="",
        SPEECHMATICS_API_KEY="",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup", "status", "serve", "stop", "check"])
    args = parser.parse_args()
    if args.command == "stop":
        try:
            event = win32event.OpenEvent(win32event.EVENT_MODIFY_STATE, False, STOP_EVENT)
        except pywintypes.error as exc:
            if exc.winerror == 2:
                print("Local API is already stopped.")
                return
            raise
        win32event.SetEvent(event)
        print("Requested local API shutdown.")
        return
    settings = read_settings()
    if args.command == "setup":
        configure(settings)
        return
    if args.command == "status":
        for name in ("hash", "deepl"):
            print("Studio" if name == "hash" else name, "configured" if settings.get(name) else "missing")
        return
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "backend"))
    load_api_environment(settings)
    if args.command == "check":
        from app.translation.providers import DeepLTranslatorProvider
        if not settings.get("deepl"):
            raise SystemExit("No DeepL key saved.")
        try:
            DeepLTranslatorProvider().usage()
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            raise SystemExit(f"DeepL check failed ({code or 'connection or response error'}).") from None
        print("DeepL accepted the key.")
        return
    import uvicorn
    os.environ["BAYAN_CPU_WHISPER_PATH"] = str(ROOT / "models" / "whisper-small-cpu")
    os.environ.update(VAD_FORCED_BOUNDARY_SECONDS="9", VAD_HARD_BOUNDARY_SECONDS="12")
    event = win32event.CreateEvent(None, False, False, STOP_EVENT)
    if win32api.GetLastError() == 183:
        raise SystemExit("Local API is already running.")
    server = uvicorn.Server(uvicorn.Config("app.main:app", host="127.0.0.1", port=8000, access_log=False))

    def wait_for_stop():
        win32event.WaitForSingleObject(event, win32event.INFINITE)
        server.should_exit = True

    threading.Thread(target=wait_for_stop, daemon=True).start()
    with contextlib.suppress(KeyboardInterrupt):  # Ctrl+C is a normal stop
        server.run()


if __name__ == "__main__":
    main()
