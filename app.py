import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, ImageTk

# Project configuration
PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_PATH = RESULTS_DIR / "rice_leaf_model.keras"
CLASS_PATH = RESULTS_DIR / "class_names.json"
IMG_SIZE = 128
LOW_CONFIDENCE = 70  # percent; below this the user is asked to double-check

# Colours
BG, CARD, LINE = "#F3F6F1", "#FFFFFF", "#D5DFD3"
GREEN, GREEN_DARK, GREEN_SOFT = "#20583A", "#163F29", "#E3EEE5"
TEXT, MUTED, AMBER = "#1C2B21", "#5F6F64", "#8A5300"
FONT = "Segoe UI"


def pretty(name):
    return name.replace("_", " ").title()


def preprocess_image(path):
    with Image.open(path) as img:
        img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        array = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def load_resources():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return model, json.load(file)


class RiceLeafApp:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.class_names = []
        self.image = None       # preview copy of the chosen photo
        self.image_path = None
        self.photo = None
        self.scores = []        # (name, percent), highest first
        self.busy = True

        root.title("Rice Leaf Disease Classification")
        root.configure(bg=BG)
        width = min(980, root.winfo_screenwidth() - 40)
        height = min(660, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}")
        root.minsize(min(820, width), min(600, height))

        self.setup_styles()
        self.build_ui()
        self.bind_keys()
        self.update_buttons()
        self.run_in_background(load_resources, self.on_model_ready,
                               self.on_model_failed)

    # ---------- Layout ----------
    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")  # same button colours on every OS
        looks = {
            "Primary": (GREEN, "white", GREEN_DARK),
            "Secondary": (GREEN_SOFT, GREEN, LINE),
        }
        for name, (bg, fg, hover) in looks.items():
            key = f"{name}.TButton"
            style.configure(key, background=bg, foreground=fg,
                            font=(FONT, 11, "bold"), padding=(16, 10),
                            borderwidth=0, focuscolor=fg)
            style.map(
                key,
                background=[("disabled", "#E8ECE7"), ("active", hover)],
                foreground=[("disabled", "#8A968D")])
        style.configure("TProgressbar", background=GREEN,
                        troughcolor=GREEN_SOFT, borderwidth=0)

    def label(self, parent, text="", size=11, color=TEXT, bold=False, **kw):
        font = (FONT, size, "bold") if bold else (FONT, size)
        return tk.Label(parent, text=text, font=font, fg=color,
                        bg=parent["bg"], anchor="w", justify="left", **kw)

    def build_ui(self):
        header = tk.Frame(self.root, bg=GREEN, padx=24, pady=14)
        header.pack(fill="x")
        self.label(header, "Rice Leaf Disease Classification", 19,
                   "white", True).pack(fill="x")
        self.label(header, "EES5229 Mini Project", 10,
                   "#CFE3D5").pack(fill="x")

        self.status = self.label(self.root, "Loading the model…", 10, MUTED,
                                 padx=24, pady=8)
        self.status.pack(side="bottom", fill="x")

        body = tk.Frame(self.root, bg=BG, padx=24, pady=18)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        # Left: photo and actions
        self.canvas = tk.Canvas(body, bg=CARD, highlightthickness=2,
                                highlightbackground=LINE,
                                highlightcolor=GREEN, cursor="hand2",
                                takefocus=True, width=400, height=300)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self.draw_preview())
        self.canvas.bind("<Button-1>", lambda e: self.select_image())

        actions = tk.Frame(body, bg=BG)
        actions.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self.select_button = ttk.Button(
            actions, text="Choose image", style="Secondary.TButton",
            command=self.select_image)
        self.select_button.pack(side="left")
        self.clear_button = ttk.Button(
            actions, text="Clear", style="Secondary.TButton",
            command=self.clear)
        self.clear_button.pack(side="left", padx=8)
        self.predict_button = ttk.Button(
            actions, text="Analyse leaf", style="Primary.TButton",
            command=self.predict)
        self.predict_button.pack(side="right")

        # Right: results
        panel = tk.Frame(body, bg=CARD, width=330, padx=20, pady=18,
                         highlightthickness=1, highlightbackground=LINE)
        panel.grid(row=0, column=1, rowspan=2, sticky="ns", padx=(18, 0))
        panel.pack_propagate(False)

        self.label(panel, "Result", 11, MUTED).pack(fill="x")
        self.result = self.label(panel, size=19, color=GREEN, bold=True,
                                 wraplength=285)
        self.result.pack(fill="x", pady=(4, 2))
        self.detail = self.label(panel, wraplength=285)
        self.detail.pack(fill="x")
        self.progress = ttk.Progressbar(panel, mode="indeterminate")
        self.bars = tk.Canvas(panel, bg=CARD, highlightthickness=0)
        self.bars.pack(side="bottom", fill="both", expand=True, pady=(16, 0))
        self.show_message("Getting ready", "The model is loading.")

    def bind_keys(self):
        self.root.bind("<Control-o>", lambda e: self.select_image())
        self.root.bind("<Return>", lambda e: self.predict())
        self.root.bind("<Escape>", lambda e: self.clear())

    # ---------- Display ----------
    def show_message(self, title, detail, color=MUTED):
        self.result.config(text=title)
        self.detail.config(text=detail, fg=color)
        self.bars.delete("all")

    def update_buttons(self):
        def state(enabled):
            return ["!disabled"] if enabled else ["disabled"]

        self.select_button.state(state(not self.busy))
        self.clear_button.state(state(not self.busy and self.image))
        self.predict_button.state(
            state(not self.busy and self.image and self.model))

    def draw_preview(self):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if self.image is None:
            c.create_text(w / 2, h / 2 - 14, text="Choose a rice leaf photo",
                          font=(FONT, 15, "bold"), fill=GREEN)
            c.create_text(w / 2, h / 2 + 18,
                          text="Click here or press Ctrl+O (JPG or PNG)",
                          font=(FONT, 10), fill=MUTED)
            return
        view = self.image.copy()
        view.thumbnail((max(w - 24, 1), max(h - 24, 1)))
        self.photo = ImageTk.PhotoImage(view)
        c.create_image(w / 2, h / 2, image=self.photo)

    def draw_scores(self):
        self.bars.delete("all")
        self.bars.update_idletasks()
        width = self.bars.winfo_width()
        for i, (name, score) in enumerate(self.scores[:5]):
            y = i * 46
            self.bars.create_text(0, y, text=name, anchor="nw",
                                  font=(FONT, 10), fill=TEXT)
            self.bars.create_text(width, y, text=f"{score:.1f}%",
                                  anchor="ne", font=(FONT, 10), fill=MUTED)
            self.bars.create_rectangle(0, y + 24, width, y + 32,
                                       fill=GREEN_SOFT, width=0)
            self.bars.create_rectangle(
                0, y + 24, width * score / 100, y + 32,
                fill=GREEN if i == 0 else "#8FB39B", width=0)

    # ---------- Actions ----------
    def run_in_background(self, work, on_done, on_error):
        """Run slow work in a thread so the window stays responsive."""
        outcome = {}

        def worker():
            try:
                outcome["value"] = work()
            except Exception as error:
                outcome["error"] = error

        thread = threading.Thread(target=worker, daemon=True)

        def check():
            if thread.is_alive():
                self.root.after(100, check)
                return
            self.busy = False
            self.progress.stop()
            self.progress.pack_forget()
            if "error" in outcome:
                on_error(outcome["error"])
            else:
                on_done(outcome["value"])
            self.update_buttons()

        self.busy = True
        self.progress.pack(fill="x", pady=(12, 0))
        self.progress.start(12)
        self.update_buttons()
        thread.start()
        self.root.after(100, check)

    def on_model_ready(self, resources):
        self.model, self.class_names = resources
        self.status.config(text="Model ready")
        self.ready_message()

    def on_model_failed(self, error):
        self.status.config(text="Model not loaded")
        self.show_message(
            "Model not loaded",
            "Check the files in the results folder, then restart.", AMBER)
        messagebox.showerror("Could not load the model", str(error))

    def ready_message(self):
        if self.model is None:
            self.show_message("Model not loaded",
                              "Restart the app to try again.", AMBER)
        elif self.image is None:
            self.show_message("No image yet",
                              "Choose a clear, close-up photo of one leaf.")
        else:
            self.show_message("Ready to analyse",
                              "Press Analyse leaf or Enter.")

    def select_image(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            title="Select rice leaf image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png"),
                       ("All files", "*.*")])
        if not path:
            return
        try:
            with Image.open(path) as img:
                image = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as error:
            messagebox.showerror(
                "Could not open image",
                f"Choose a valid JPG or PNG file.\n\n{error}")
            return
        self.image, self.image_path = image, path
        self.status.config(text=f"Selected: {Path(path).name}")
        self.draw_preview()
        self.ready_message()
        self.update_buttons()

    def predict(self):
        if self.busy or self.image is None or self.model is None:
            return
        path = self.image_path

        def work():
            batch = preprocess_image(path)
            return self.model.predict(batch, verbose=0)[0]

        self.show_message("Analysing…", "This takes a moment.")
        self.run_in_background(work, self.on_prediction,
                               self.on_prediction_failed)

    def on_prediction(self, prediction):
        order = np.argsort(prediction)[::-1]
        self.scores = [(pretty(self.class_names[i]),
                        float(prediction[i]) * 100) for i in order]
        name, score = self.scores[0]
        if score < LOW_CONFIDENCE:
            self.show_message(
                name,
                f"Low confidence: {score:.1f}%. Try a sharper photo "
                "or ask an expert to confirm.", AMBER)
        else:
            self.show_message(name, f"Confidence: {score:.1f}%", TEXT)
        self.draw_scores()

    def on_prediction_failed(self, error):
        self.show_message("Analysis failed",
                          "Try again or choose another image.", AMBER)
        messagebox.showerror("Prediction error", str(error))

    def clear(self):
        if self.busy:
            return
        self.image = self.image_path = self.photo = None
        self.status.config(
            text="Model ready" if self.model else "Model not loaded")
        self.draw_preview()
        self.ready_message()
        self.update_buttons()


if __name__ == "__main__":
    window = tk.Tk()
    RiceLeafApp(window)
    window.mainloop()