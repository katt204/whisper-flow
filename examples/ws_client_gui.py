"""
Simple GUI WebSocket transcription client.

Features:
- Captures system output (loopback) when available, falls back to default input.
- Streams PCM bytes to server WebSocket (`/ws`).
- Displays partial and final transcripts in a simple UI.
- Buttons to copy last final text and open Google Translate or ChatGPT in the browser.
- Automatically opens Google Translate and ChatGPT at startup (reuses existing tabs).
- Uses Playwright for reliable browser control (fallback to webbrowser + pyautogui for Translate only).
- Global hotkeys (work even when app is not focused) using the `keyboard` library.
- Playwright browser window is pinned on top (`--always-on-top`).

Notes:
- Requires `PyAudio`, `websocket-client`, `pyperclip`, `playwright`, and `keyboard`.
- Run `playwright install` to install browser engines.
- On Linux, `keyboard` may require root privileges. Use `sudo` or set up permissions.
- Server URL is configurable in the UI. Default: ws://localhost:8181/ws
- Shortcuts can be customized by clicking "Change" and pressing the desired key combination.
"""

import json
import threading
import socket
import time
import webbrowser
import urllib.parse
import tkinter as tk
from tkinter import ttk, scrolledtext
import subprocess
import shutil

import pyperclip
import pyaudio
import numpy as np
try:
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover - optional
    sync_playwright = None
import websocket

try:
    import pyautogui
except Exception:  # pragma: no cover - optional dependency fallback
    pyautogui = None

try:
    import keyboard
except Exception:
    keyboard = None

# Audio settings expected by server
SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK = 1024


def find_loopback_device_index(pa: pyaudio.PyAudio):
    """Try to find a WASAPI loopback device on Windows (best-effort).
    Returns None if not found (use default input device).
    """
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        name = info.get("name", "").lower()
        if "loopback" in name or "stereo mix" in name or "what u hear" in name:
            return i
    return None


def open_url_in_browser(url):
    """Open URL using Chrome if available, else fallback to default browser.
    This reuses an existing window/tab if the URL is already open.
    """
    # List of possible Chrome executables
    chrome_paths = [
        "google-chrome",
        "chrome",
        "chromium",
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    ]
    for path in chrome_paths:
        if shutil.which(path) is not None:
            try:
                subprocess.Popen([path, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except Exception:
                pass
    # Fallback to default browser
    webbrowser.open(url, new=0)  # new=0 tries to reuse the same window


class _BrowserController:
    """Playwright-based controller that reuses an existing browser context/page when possible.

    This is the primary method; if Playwright is not installed or fails, the controller is None
    and the client falls back to `webbrowser` + `pyautogui` paste (only for Translate).
    """

    def __init__(self):
        self._pw = None
        self._browser = None
        self._context = None
        self._translate_page = None
        self._chat_page = None
        try:
            self._pw = sync_playwright().start() if sync_playwright else None
            if self._pw:
                # Prefer installed Chrome/Edge when possible, otherwise use Chromium.
                # Pass --always-on-top to keep browser window pinned on top.
                try:
                    self._browser = self._pw.chromium.launch(
                        channel="chrome",
                        headless=False,
                        args=["--always-on-top"]
                    )
                except Exception:
                    self._browser = self._pw.chromium.launch(
                        headless=False,
                        args=["--always-on-top"]
                    )
                self._context = self._browser.new_context()
        except Exception as e:
            print(f"Playwright initialization failed: {e}")
            self._pw = None

    def _ensure(self):
        return self._pw is not None and self._browser is not None and self._context is not None

    def close(self):
        try:
            if self._context:
                self._context.close()
            if self._browser:
                self._browser.close()
            if self._pw:
                self._pw.stop()
        except Exception:
            pass

    def open_or_reuse(self, url: str):
        """Open or reuse an existing tab for the given URL host, without refreshing existing pages."""
        if not self._ensure():
            return False
        try:
            target_host = urllib.parse.urlparse(url).hostname
            for p in self._context.pages:
                if target_host and target_host in (p.url or ""):
                    p.bring_to_front()
                    return True
            p = self._context.new_page()
            p.goto(url)
            return True
        except Exception:
            return False

    def open_startup_pages(self):
        """Open Google Translate and ChatGPT tabs at startup, reusing them later."""
        if not self._ensure():
            return False
        try:
            if self._translate_page is None or self._translate_page.is_closed():
                self._translate_page = self._context.new_page()
                self._translate_page.goto("https://translate.google.com/")
            if self._chat_page is None or self._chat_page.is_closed():
                self._chat_page = self._context.new_page()
                self._chat_page.goto("https://chat.openai.com/chat")
            return True
        except Exception as e:
            print(f"Startup page error: {e}")
            return False

    def paste_into_translate(self, text: str):
        if not self._ensure():
            return False
        try:
            if self._translate_page is None or self._translate_page.is_closed():
                self._translate_page = self._context.new_page()
                self._translate_page.goto("https://translate.google.com/")
            page = self._translate_page
            page.bring_to_front()
            # Wait for the source textarea to be ready
            page.wait_for_selector('textarea[aria-label*="Source"]', timeout=5000)
            # Focus and fill
            page.focus('textarea[aria-label*="Source"]')
            page.fill('textarea[aria-label*="Source"]', text)
            return True
        except Exception as e:
            print(f"Translate paste error: {e}")
            return False

    def paste_into_chatgpt(self, text: str):
        """Insert `text` into the ChatGPT input box reliably."""
        if not self._ensure():
            return False
        try:
            if self._chat_page is None or self._chat_page.is_closed():
                self._chat_page = self._context.new_page()
                self._chat_page.goto("https://chat.openai.com/chat")

            page = self._chat_page
            page.bring_to_front()

            # Wait for the main textarea to be visible (ChatGPT uses id="prompt-textarea")
            try:
                page.wait_for_selector('#prompt-textarea', state='visible', timeout=8000)
            except Exception:
                # Fallback to other selectors if the id isn't found
                page.wait_for_selector('textarea[placeholder*="Send"]', state='visible', timeout=3000)

            # Focus and fill
            page.focus('#prompt-textarea')
            page.fill('#prompt-textarea', text)
            # Verify it was set
            value = page.input_value('#prompt-textarea')
            if value.strip() == text.strip():
                return True

            # If fill didn't work, try evaluate + events
            result = page.evaluate("""
                (t) => {
                    const ta = document.querySelector('#prompt-textarea');
                    if (!ta) return false;
                    ta.focus();
                    ta.value = t;
                    ta.dispatchEvent(new Event('input', { bubbles: true }));
                    ta.dispatchEvent(new Event('change', { bubbles: true }));
                    return true;
                }
            """, text)
            if result:
                return True

            # Last resort: simulate Ctrl+V
            page.keyboard.press("Control+V")
            time.sleep(0.3)
            return True
        except Exception as e:
            print(f"ChatGPT paste error: {e}")
            return False


# Singleton controller (created on first use)
_BROWSER_CTRL = None

def get_browser_controller():
    global _BROWSER_CTRL
    if _BROWSER_CTRL is None and sync_playwright:
        try:
            _BROWSER_CTRL = _BrowserController()
        except Exception:
            _BROWSER_CTRL = None
    return _BROWSER_CTRL


class WSClientGUI:
    def __init__(self, master):
        self.master = master
        master.title("WhisperFlow Client")
        master.geometry("820x650")  # Slightly larger to fit new UI element
        master.resizable(True, True)
        master.attributes("-topmost", True)

        # ---- Variables ----
        self.url_var = tk.StringVar(value="ws://localhost:8181/ws")
        self.model_var = tk.StringVar(value="base")
        self.lang_var = tk.StringVar(value="es")
        self.current_text_var = tk.StringVar(value="Waiting for speech...")
        self.status_var = tk.StringVar(value="Ready")
        self.bytes_sent_var = tk.StringVar(value="0")
        # Shortcut variables (defaults: F8, F9, F10, Ctrl+Space)
        self.translate_shortcut_var = tk.StringVar(value="F8")
        self.chatgpt_shortcut_var = tk.StringVar(value="F9")
        self.clear_shortcut_var = tk.StringVar(value="F10")
        self.toggle_shortcut_var = tk.StringVar(value="Ctrl+Space")
        self.pin_var = tk.BooleanVar(value=True)

        # ---- Internal state ----
        self._ws = None
        self._audio_thread = None
        self._recv_thread = None
        self._stop_event = threading.Event()
        self._last_final = ""
        self._final_url = None
        self._ipv4_attempted = False
        self._bytes_sent = 0
        self._current_sentence = ""
        self._full_transcript = ""
        self._shortcut_bindings = {}  # Tkinter bindings
        self._recording = None  # which action is being recorded
        self._hotkey_processing = False  # debounce flag for global hotkeys
        self._global_hotkeys = []  # list of registered global hotkey IDs

        # ---- Build UI ----
        self._build_ui()

        # Apply shortcuts and pin state
        self._apply_shortcuts()
        self._toggle_pin()

        # ---- Launch Playwright browser tabs at startup ----
        self.master.after(100, self._setup_browser_tabs)

        # ---- Register global hotkeys ----
        self._register_global_hotkeys()

    def _build_ui(self):
        # Main container with padding
        main_frame = ttk.Frame(self.master, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ---- Connection frame ----
        conn_frame = ttk.LabelFrame(main_frame, text="Connection", padding="5")
        conn_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(conn_frame, text="WebSocket URL:").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        url_entry = ttk.Entry(conn_frame, textvariable=self.url_var, width=50)
        url_entry.grid(row=0, column=1, sticky="we", padx=4, pady=2)

        self.start_btn = ttk.Button(conn_frame, text="Start", command=self.start, width=10)
        self.start_btn.grid(row=0, column=2, padx=4, pady=2)
        self.stop_btn = ttk.Button(conn_frame, text="Stop", command=self.stop, state=tk.DISABLED, width=10)
        self.stop_btn.grid(row=0, column=3, padx=4, pady=2)

        ttk.Checkbutton(conn_frame, text="Pin", variable=self.pin_var, command=self._toggle_pin).grid(row=0, column=4, padx=4)
        ttk.Label(conn_frame, textvariable=self.status_var, foreground="#333").grid(row=0, column=5, sticky="e", padx=4)

        # ---- Model & Language frame ----
        model_frame = ttk.LabelFrame(main_frame, text="Recognition Settings", padding="5")
        model_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(model_frame, text="Model:").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.model_menu = ttk.OptionMenu(model_frame, self.model_var, "base", "tiny", "tiny.en", "tiny.en.pt", "small", "base")
        self.model_menu.config(width=16)
        self.model_menu.grid(row=0, column=1, sticky="w", padx=4, pady=2)

        ttk.Label(model_frame, text="Language:").grid(row=0, column=2, sticky="w", padx=4, pady=2)
        self.lang_menu = ttk.OptionMenu(model_frame, self.lang_var, "es", "en", "es", "zh", "zh-cn", "zh-tw")
        self.lang_menu.config(width=16)
        self.lang_menu.grid(row=0, column=3, sticky="w", padx=4, pady=2)

        # ---- Audio Device frame ----
        audio_frame = ttk.LabelFrame(main_frame, text="Audio", padding="5")
        audio_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(audio_frame, text="Device:").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.device_var = tk.StringVar(value="auto")
        self.device_menu = ttk.OptionMenu(audio_frame, self.device_var, "auto")
        self.device_menu.config(width=50)
        self.device_menu.grid(row=0, column=1, sticky="we", padx=4, pady=2)
        self._populate_device_list()

        # ---- Action Buttons ----
        action_frame = ttk.Frame(main_frame)
        action_frame.pack(fill=tk.X, pady=(0, 5))

        self.copy_btn = ttk.Button(action_frame, text="Copy & Translate", command=self.copy_and_translate, width=18)
        self.copy_btn.pack(side=tk.LEFT, padx=4)
        self.open_chatgpt_btn = ttk.Button(action_frame, text="Copy & ChatGPT", command=self.copy_and_chatgpt, width=18)
        self.open_chatgpt_btn.pack(side=tk.LEFT, padx=4)
        self.clear_btn = ttk.Button(action_frame, text="Clear Transcript", command=self.clear_transcript, width=18)
        self.clear_btn.pack(side=tk.LEFT, padx=4)

        # ---- Shortcuts Panel (now with 4 shortcuts) ----
        shortcut_frame = ttk.LabelFrame(main_frame, text="Shortcuts (click Change and press a key combination)", padding="5")
        shortcut_frame.pack(fill=tk.X, pady=(0, 5))

        # Translate
        ttk.Label(shortcut_frame, text="Translate:").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Label(shortcut_frame, textvariable=self.translate_shortcut_var, relief="sunken", padding=(4, 2), width=14).grid(row=0, column=1, padx=4)
        ttk.Button(shortcut_frame, text="Change", command=lambda: self._start_recording_shortcut("translate")).grid(row=0, column=2, padx=2)

        # ChatGPT
        ttk.Label(shortcut_frame, text="ChatGPT:").grid(row=0, column=3, sticky="w", padx=(20, 4), pady=2)
        ttk.Label(shortcut_frame, textvariable=self.chatgpt_shortcut_var, relief="sunken", padding=(4, 2), width=14).grid(row=0, column=4, padx=4)
        ttk.Button(shortcut_frame, text="Change", command=lambda: self._start_recording_shortcut("chatgpt")).grid(row=0, column=5, padx=2)

        # Clear
        ttk.Label(shortcut_frame, text="Clear:").grid(row=0, column=6, sticky="w", padx=(20, 4), pady=2)
        ttk.Label(shortcut_frame, textvariable=self.clear_shortcut_var, relief="sunken", padding=(4, 2), width=14).grid(row=0, column=7, padx=4)
        ttk.Button(shortcut_frame, text="Change", command=lambda: self._start_recording_shortcut("clear")).grid(row=0, column=8, padx=2)

        # Toggle (Start/Stop)
        ttk.Label(shortcut_frame, text="Toggle:").grid(row=1, column=0, sticky="w", padx=4, pady=2)
        ttk.Label(shortcut_frame, textvariable=self.toggle_shortcut_var, relief="sunken", padding=(4, 2), width=14).grid(row=1, column=1, padx=4)
        ttk.Button(shortcut_frame, text="Change", command=lambda: self._start_recording_shortcut("toggle")).grid(row=1, column=2, padx=2)

        # Grid weights for expansion
        for col in range(9):
            shortcut_frame.columnconfigure(col, weight=1)

        # ---- Current transcription ----
        ttk.Label(main_frame, text="Current transcription:").pack(anchor="w", pady=(5, 0))
        self.current_label = ttk.Label(
            main_frame,
            textvariable=self.current_text_var,
            anchor="w",
            justify="left",
            background="#f9f9f9",
            relief="sunken",
            padding=(4, 4),
        )
        self.current_label.pack(fill=tk.X, pady=(0, 5))

        # ---- Log area ----
        self.log = scrolledtext.ScrolledText(main_frame, width=80, height=10, wrap=tk.WORD)
        self.log.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        # ---- Status bar ----
        status_frame = ttk.Frame(main_frame)
        status_frame.pack(fill=tk.X, pady=(0, 0))
        ttk.Label(status_frame, text="Bytes sent:").pack(side=tk.LEFT, padx=4)
        ttk.Label(status_frame, textvariable=self.bytes_sent_var).pack(side=tk.LEFT, padx=4)

        ttk.Label(status_frame, text="Shortcuts:").pack(side=tk.LEFT, padx=(20, 4))
        # Show all four shortcuts
        for var, name in [(self.translate_shortcut_var, "Translate"), 
                          (self.chatgpt_shortcut_var, "ChatGPT"),
                          (self.clear_shortcut_var, "Clear"),
                          (self.toggle_shortcut_var, "Toggle")]:
            ttk.Label(status_frame, textvariable=var).pack(side=tk.LEFT, padx=2)
            ttk.Label(status_frame, text=name + ",").pack(side=tk.LEFT)

    def _populate_device_list(self):
        pa = pyaudio.PyAudio()
        items = ["auto"]
        try:
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                if info.get("maxInputChannels", 0) > 0:
                    items.append(f"{i}: {info.get('name')}")
        except Exception:
            pass
        finally:
            try:
                pa.terminate()
            except Exception:
                pass

        menu = self.device_menu["menu"]
        menu.delete(0, "end")
        for it in items:
            menu.add_command(label=it, command=lambda v=it: self.device_var.set(v))

    # ---- Shortcut handling ----
    def _apply_shortcuts(self):
        """Rebind all Tkinter shortcuts from current StringVars."""
        for event in list(self._shortcut_bindings):
            self.master.unbind_all(event)
        self._shortcut_bindings.clear()

        for shortcut_text, callback in [
            (self.translate_shortcut_var.get(), self.copy_and_translate),
            (self.chatgpt_shortcut_var.get(), self.copy_and_chatgpt),
            (self.clear_shortcut_var.get(), self.clear_transcript),
            (self.toggle_shortcut_var.get(), self.toggle_start_stop),
        ]:
            event = self._build_event_string(shortcut_text)
            if event:
                self.master.bind_all(event, lambda _event=None, cb=callback: cb())
                self._shortcut_bindings[event] = callback

        # Also update global hotkeys
        self._register_global_hotkeys()

    def _build_event_string(self, shortcut_text: str):
        """Convert a shortcut string like 'Ctrl+T' to Tkinter event string '<Control-KeyPress-t>'."""
        if not shortcut_text:
            return None
        parts = [p.strip() for p in shortcut_text.split("+")] if "+" in shortcut_text else [shortcut_text.strip()]
        if len(parts) == 1:
            key = parts[0]
            if key.lower().startswith("f") and key[1:].isdigit():
                return f"<{key.upper()}>"
            else:
                return f"<{key.lower()}>"
        else:
            modifiers = []
            key = parts[-1]
            for mod in parts[:-1]:
                mod_l = mod.lower()
                if mod_l == "ctrl":
                    modifiers.append("Control")
                elif mod_l == "alt":
                    modifiers.append("Alt")
                elif mod_l == "shift":
                    modifiers.append("Shift")
                elif mod_l in ("cmd", "command"):
                    modifiers.append("Command")
                else:
                    return None
            return "<" + "-".join(modifiers + ["KeyPress", key.lower()]) + ">"

    # ---- Global hotkey registration (using keyboard library) ----
    def _register_global_hotkeys(self):
        """Register global hotkeys using the keyboard library."""
        self._unregister_global_hotkeys()

        if keyboard is None:
            self.log_msg("Global hotkeys disabled: 'keyboard' library not installed.")
            return

        try:
            self._add_global_hotkey(self.translate_shortcut_var.get(), self._hotkey_translate)
            self._add_global_hotkey(self.chatgpt_shortcut_var.get(), self._hotkey_chatgpt)
            self._add_global_hotkey(self.clear_shortcut_var.get(), self._hotkey_clear)
            self._add_global_hotkey(self.toggle_shortcut_var.get(), self._hotkey_toggle)

            if self._global_hotkeys:
                self.log_msg(f"Global hotkeys registered: {', '.join(self._global_hotkeys)}")
            else:
                self.log_msg("No global hotkeys registered (invalid shortcuts).")
        except Exception as e:
            self.log_msg(f"Failed to register global hotkeys: {e}")

    def _unregister_global_hotkeys(self):
        """Remove all previously registered global hotkeys."""
        if keyboard is None:
            return
        for hotkey in self._global_hotkeys:
            try:
                keyboard.remove_hotkey(hotkey)
            except Exception:
                pass
        self._global_hotkeys.clear()

    def _add_global_hotkey(self, shortcut_text: str, callback):
        """Convert shortcut text to keyboard format and add hotkey."""
        if not shortcut_text:
            return
        # Convert "Ctrl+T" to "ctrl+t" for keyboard library
        parts = [p.strip() for p in shortcut_text.split("+") if p.strip()]
        if not parts:
            return
        key = parts[-1].lower()
        # Map modifiers: Ctrl->ctrl, Alt->alt, Shift->shift, Cmd->command (Mac) or windows (Windows)
        mod_map = {
            "ctrl": "ctrl",
            "alt": "alt",
            "shift": "shift",
            "cmd": "command",  # Works on Mac; on Windows it may be 'windows'
        }
        modifiers = [mod_map.get(p.lower(), p.lower()) for p in parts[:-1]]
        if modifiers:
            hotkey_str = "+".join(modifiers + [key])
        else:
            hotkey_str = key

        try:
            hook_id = keyboard.add_hotkey(hotkey_str, callback)
            self._global_hotkeys.append(hook_id)
        except Exception as e:
            self.log_msg(f"Failed to add global hotkey '{shortcut_text}': {e}")

    # ---- Wrapper functions for global hotkeys (with debounce) ----
    def _hotkey_translate(self):
        if self._hotkey_processing:
            return
        self._hotkey_processing = True
        try:
            self.master.after(0, self.copy_and_translate)
        finally:
            self.master.after(200, lambda: setattr(self, '_hotkey_processing', False))

    def _hotkey_chatgpt(self):
        if self._hotkey_processing:
            return
        self._hotkey_processing = True
        try:
            self.master.after(0, self.copy_and_chatgpt)
        finally:
            self.master.after(200, lambda: setattr(self, '_hotkey_processing', False))

    def _hotkey_clear(self):
        if self._hotkey_processing:
            return
        self._hotkey_processing = True
        try:
            self.master.after(0, self.clear_transcript)
        finally:
            self.master.after(200, lambda: setattr(self, '_hotkey_processing', False))

    def _hotkey_toggle(self):
        if self._hotkey_processing:
            return
        self._hotkey_processing = True
        try:
            self.master.after(0, self.toggle_start_stop)
        finally:
            self.master.after(200, lambda: setattr(self, '_hotkey_processing', False))

    # ---- Shortcut recording ----
    def _start_recording_shortcut(self, action):
        if self._recording is not None:
            self._cancel_recording()
        self._recording = action
        self.status_var.set(f"Press a key combination for '{action}' (Escape to cancel)")
        self._unregister_global_hotkeys()  # Avoid conflicts
        self.master.bind("<Key>", self._handle_key_for_shortcut)
        self.master.bind("<Escape>", self._cancel_recording)

    def _handle_key_for_shortcut(self, event):
        if self._recording is None:
            return
        # Ignore modifier-only key presses
        if event.keysym in ("Control_L", "Control_R", "Shift_L", "Shift_R",
                            "Alt_L", "Alt_R", "Meta_L", "Meta_R"):
            return

        # Use only relevant modifier bits: Control(4), Shift(1), Alt(8), Meta(64)
        MOD_MASK = 0x4 | 0x1 | 0x8 | 0x40
        mod_state = event.state & MOD_MASK
        modifiers = []
        if mod_state & 0x4:
            modifiers.append("Ctrl")
        if mod_state & 0x1:
            modifiers.append("Shift")
        if mod_state & 0x8:
            modifiers.append("Alt")
        if mod_state & 0x40:
            modifiers.append("Cmd")

        key = event.keysym
        # For letters, make them uppercase if they are single characters
        if len(key) == 1:
            key = key.upper()
        shortcut_str = "+".join(modifiers + [key]) if modifiers else key

        # Update the appropriate shortcut variable
        if self._recording == "translate":
            self.translate_shortcut_var.set(shortcut_str)
        elif self._recording == "chatgpt":
            self.chatgpt_shortcut_var.set(shortcut_str)
        elif self._recording == "clear":
            self.clear_shortcut_var.set(shortcut_str)
        elif self._recording == "toggle":
            self.toggle_shortcut_var.set(shortcut_str)

        self._apply_shortcuts()
        self.status_var.set(f"Shortcut set to {shortcut_str}")
        self._cancel_recording()

    def _cancel_recording(self, event=None):
        self._recording = None
        self.master.unbind("<Key>")
        self.master.unbind("<Escape>")
        self.status_var.set("Ready")
        self._register_global_hotkeys()  # Re-enable global hotkeys

    def _toggle_pin(self):
        self.master.attributes("-topmost", self.pin_var.get())

    def _setup_browser_tabs(self):
        """Launch Playwright browser and open the two pages at startup."""
        ctrl = get_browser_controller()
        if ctrl:
            loaded = ctrl.open_startup_pages()
            if loaded:
                self.log_msg("Playwright browser opened ChatGPT and Google Translate tabs (always-on-top).")
            else:
                self.log_msg("Failed to initialize Playwright browser pages; ChatGPT will not work.")
        else:
            self.log_msg("Playwright not available; ChatGPT will not work. Translate will fallback to default browser.")

    # ---- Core methods ----
    def log_msg(self, msg: str):
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)

    def start(self):
        url = self.url_var.get().strip()
        if not url:
            self.log_msg("Provide a WebSocket URL first")
            return
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self._stop_event.clear()
        self.status_var.set("Connecting...")

        parsed = urllib.parse.urlparse(url)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        if self.model_var.get():
            query["model_name"] = self.model_var.get()
        if self.lang_var.get():
            query["lang"] = self.lang_var.get()
        parsed = parsed._replace(query=urllib.parse.urlencode(query))
        url = urllib.parse.urlunparse(parsed)

        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        final_url = url

        def find_working_ip(h):
            try:
                addrs = socket.getaddrinfo(h, port, 0, socket.SOCK_STREAM)
            except Exception as exc:
                self.log_msg(f"Name lookup failed for {h}:{port}: {exc}")
                return None
            addrs.sort(key=lambda a: 0 if a[0] == socket.AF_INET else 1)
            for family, _, _, _, sockaddr in addrs:
                ip = sockaddr[0]
                try:
                    sock = socket.socket(family, socket.SOCK_STREAM)
                    sock.settimeout(3)
                    sock.connect((ip, port))
                    sock.close()
                    return ip
                except Exception:
                    continue
            return None

        ip = find_working_ip(host)
        if ip is None:
            if host == "localhost":
                ip = find_working_ip("127.0.0.1")
            if ip is None:
                self.log_msg("Unable to reach the server; check that the server is running and the port is reachable")
                self.start_btn.config(state=tk.NORMAL)
                self.stop_btn.config(state=tk.DISABLED)
                return

        if ip and ip != host:
            final_url = url.replace(host, ip)
            self.log_msg(f"Connecting using resolved IP {ip}: {final_url}")

        self._final_url = final_url
        self._ipv4_attempted = False
        self._start_ws_app(final_url)

    def toggle_start_stop(self):
        if self.start_btn.cget("state") == tk.NORMAL:
            self.start()
        else:
            self.stop()

    def _start_ws_app(self, url):
        try:
            if self._ws:
                try:
                    self._ws.close()
                except Exception:
                    pass
                self._ws = None
        except Exception:
            pass

        try:
            self._ws = websocket.WebSocketApp(
                url,
                on_message=self._on_message,
                on_open=self._on_open,
                on_error=self._on_error,
                on_close=self._on_close,
            )
        except Exception as exc:
            self.log_msg(f"Failed to create WebSocketApp: {exc}")
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
            return

        try:
            self._recv_thread = threading.Thread(
                target=self._ws.run_forever,
                kwargs={"ping_interval": 20, "ping_timeout": 10},
                daemon=True,
            )
            self._recv_thread.start()
            self.log_msg(f"Connecting to {url}...")
            self.status_var.set("Connecting...")
        except Exception as exc:
            self.log_msg(f"Failed to start WebSocket thread: {exc}")
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
            self.status_var.set("Disconnected")

    def _retry_with_ipv4(self):
        if self._ipv4_attempted:
            self.log_msg("IPv4 retry already attempted; aborting")
            return
        if not self._final_url:
            self.log_msg("No final URL available for IPv4 retry")
            return

        self._ipv4_attempted = True
        new_url = self._final_url
        if "localhost" in new_url:
            new_url = new_url.replace("localhost", "127.0.0.1")
        elif "[::1]" in new_url or "::1" in new_url:
            new_url = new_url.replace("::1", "127.0.0.1").replace("[127.0.0.1]", "127.0.0.1")
        else:
            self.log_msg("IPv4 retry: hostname not localhost/::1; not retrying")
            return

        self.log_msg(f"Retrying connection using IPv4: {new_url}")
        self._start_ws_app(new_url)

    def stop(self):
        self._stop_event.set()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("Stopped")
        self.log_msg("Stopped")

    # ---- WebSocket callbacks ----
    def _on_open(self, ws):
        self.log_msg("WebSocket opened — starting audio capture")
        self.status_var.set("Connected")
        self._audio_thread = threading.Thread(target=self._audio_capture_loop, args=(ws,), daemon=True)
        self._audio_thread.start()

    def _on_error(self, ws, err):
        self.log_msg(f"WebSocket error: {err}")
        try:
            if ("10013" in str(err) or "[WinError 10013]" in str(err)) and not self._ipv4_attempted:
                self.master.after(0, self._retry_with_ipv4)
        except Exception:
            pass

    def _on_close(self, ws, close_status_code, close_msg):
        self.log_msg(f"WebSocket closed: {close_status_code} {close_msg}")
        self.status_var.set("Disconnected")

    def _on_message(self, ws, message):
        try:
            data = json.loads(message)
            text = data.get("data", {}).get("text", "")
            is_partial = data.get("is_partial", False)
            if is_partial:
                self._current_sentence = text
                self._update_partial(text)
            else:
                self._current_sentence = ""
                self._last_final = text
                self._full_transcript = text
                self._append_final(text)
        except Exception:
            self.log_msg(f"Recv: {message}")

    def _update_partial(self, text: str):
        self.master.after(0, lambda: self.current_text_var.set(text))

    def _append_final(self, text: str):
        def ui_update():
            self.log.insert(tk.END, f"{text}\n")
            self.log.see(tk.END)
            self.current_text_var.set("")
        self.master.after(0, ui_update)

    # ---- Transcript handling ----
    def _get_text_to_copy(self) -> str:
        if self._last_final:
            return self._last_final.strip()
        if self._full_transcript:
            return self._full_transcript.strip()
        return self._current_sentence.strip()

    def reset_transcript(self):
        self._full_transcript = ""
        self._last_final = ""
        self._current_sentence = ""
        self.current_text_var.set("")
        self.log.delete("1.0", tk.END)

    def clear_transcript(self):
        self.reset_transcript()
        self.log_msg("Transcript cleared.")

    # ---- Copy actions ----
    def copy_and_translate(self):
        text = self._get_text_to_copy()
        if not text:
            self.log_msg("No text to copy")
            return
        pyperclip.copy(text)
        ctrl = get_browser_controller()
        used_pw = False
        if ctrl:
            try:
                used_pw = ctrl.paste_into_translate(text)
            except Exception as e:
                self.log_msg(f"Playwright translate error: {e}")

        if not used_pw:
            self.log_msg("Playwright failed; falling back to default browser + pyautogui.")
            open_url_in_browser("https://translate.google.com/")
            self._paste_and_enter(delay=1.5, enter=True, skip_select_all=False)

        self.reset_transcript()
        self.log_msg("Copied into Google Translate")

    def copy_and_chatgpt(self):
        """ChatGPT strictly uses Playwright; no fallback to other browsers."""
        text = self._get_text_to_copy()
        if not text:
            self.log_msg("No text to copy")
            return
        pyperclip.copy(text)
        ctrl = get_browser_controller()
        if not ctrl:
            self.log_msg("Playwright controller not available; ChatGPT paste impossible.")
            return

        success = False
        try:
            success = ctrl.paste_into_chatgpt(text)
        except Exception as e:
            self.log_msg(f"Playwright ChatGPT error: {e}")

        if success:
            self.log_msg("Copied into ChatGPT (Playwright)")
        else:
            self.log_msg("Failed to paste into ChatGPT using Playwright. Please check the browser tab and try again.")

        self.reset_transcript()

    def _paste_and_enter(self, delay: float = 1.5, enter: bool = False, skip_select_all: bool = False):
        """Fallback: send Ctrl+V (paste) and optionally Enter using pyautogui."""
        if pyautogui is None:
            self.log_msg("pyautogui not installed; please paste manually")
            return
        def do_paste():
            time.sleep(delay)
            try:
                if not skip_select_all:
                    pyautogui.hotkey("ctrl", "a")
                    time.sleep(0.05)
                pyautogui.hotkey("ctrl", "v")
                if enter:
                    time.sleep(0.05)
                    pyautogui.press("enter")
            except Exception as e:
                self.log_msg(f"Paste error: {e}")
        threading.Thread(target=do_paste, daemon=True).start()

    # ---- Audio capture ----
    def _audio_capture_loop(self, ws):
        pa = pyaudio.PyAudio()
        sel = None
        try:
            sel = self.device_var.get()
        except Exception:
            sel = "auto"

        device_index = None
        if sel and sel != "auto":
            try:
                device_index = int(str(sel).split(":", 1)[0])
            except Exception:
                device_index = None

        if device_index is None:
            device_index = find_loopback_device_index(pa)

        if device_index is not None:
            try:
                info = pa.get_device_info_by_index(device_index)
                self.log_msg(f"Using audio device index {device_index}: {info.get('name')}")
            except Exception:
                self.log_msg(f"Using audio device index {device_index}")
        else:
            self.log_msg("Using default input device")

        try:
            if device_index is not None:
                dev_info = pa.get_device_info_by_index(device_index)
            else:
                dev_info = pa.get_default_input_device_info()
        except Exception:
            dev_info = {}

        input_channels = int(dev_info.get("maxInputChannels", 1)) if dev_info else 1
        device_rate = int(dev_info.get("defaultSampleRate", SAMPLE_RATE)) if dev_info else SAMPLE_RATE

        stream = None
        try_rates = [SAMPLE_RATE, device_rate]
        used_rate = None
        tried = set()
        for r in try_rates:
            if r in tried:
                continue
            tried.add(r)
            try:
                stream = pa.open(
                    format=FORMAT,
                    channels=input_channels,
                    rate=int(r),
                    input=True,
                    frames_per_buffer=CHUNK,
                    input_device_index=device_index,
                )
                used_rate = int(r)
                break
            except Exception as exc:
                self.log_msg(f"Failed to open audio stream at {r}Hz: {exc}")
                stream = None

        if stream is None:
            self.log_msg("Unable to open audio stream; aborting capture")
            try:
                pa.terminate()
            except Exception:
                pass
            return

        self.log_msg(f"Audio capture started (rate={used_rate} channels={input_channels})")
        try:
            while not self._stop_event.is_set():
                data = stream.read(CHUNK, exception_on_overflow=False)
                out_bytes = data
                if input_channels > 1:
                    try:
                        arr = np.frombuffer(data, dtype=np.int16)
                        frames = arr.reshape(-1, input_channels)
                        mono = frames.mean(axis=1).astype(np.int16)
                        out_bytes = mono.tobytes()
                    except Exception:
                        out_bytes = data

                try:
                    ws.send(out_bytes, opcode=websocket.ABNF.OPCODE_BINARY)
                    self._bytes_sent += len(out_bytes)
                    try:
                        self.master.after(0, lambda v=str(self._bytes_sent): self.bytes_sent_var.set(v))
                    except Exception:
                        pass
                except Exception:
                    break
                time.sleep(0)
        finally:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
            try:
                pa.terminate()
            except Exception:
                pass
            self.log_msg("Audio capture stopped")


def main():
    root = tk.Tk()
    app = WSClientGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()