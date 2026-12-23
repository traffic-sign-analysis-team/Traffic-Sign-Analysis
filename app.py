"""Simple desktop UI for Traffic Sign Detection.

Run:
    python app.py
"""
import threading
import time
from pathlib import Path
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import detection
from sign_candidates import SIGN_PARAMS


def _draw_overlay(image_bgr, detections, selected_idx=None):
    """Draw bounding boxes, sign type and confidence score on a BGR image."""
    out = image_bgr.copy()
    for i, det in enumerate(detections):
        x, y, w, h = det["box"]
        is_sel = (i == selected_idx)
        box_color = (0, 200, 255) if is_sel else (0, 230, 0)
        thickness = 3 if is_sel else 2
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), box_color, thickness)

        sign_type = det.get("sign_type") or f"{det['color']} {det['shape']}"
        score = det.get("score")
        label = f"#{i + 1} {sign_type}" + (f" ({score:.2f})" if score is not None else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_top = max(th + 6, y)
        cv2.rectangle(out, (x, y_top - th - 6), (x + tw + 6, y_top), box_color, -1)
        cv2.putText(out, label, (x + 3, y_top - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


class TrafficSignApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Traffic Sign Analysis")
        self.geometry("1180x740")
        self.minsize(900, 580)

        self.dataset_images = []
        self.dataset_index = -1
        self.current_path = None
        self.current_bgr = None
        self.detections = []
        self.mask = None
        self.edges = None
        self.selected_idx = None
        self._photo = None
        self._resize_job = None

        self.pipeline_var = tk.StringVar(value=detection.PARAMS.get("pipeline", "dataset"))
        self.verify_var = tk.BooleanVar(value=bool(SIGN_PARAMS.get("use_verification", True)))
        self.view_var = tk.StringVar(value="Detected")
        self.status_var = tk.StringVar(value="Ready. Open an image or load a dataset sample.")

        self._build_ui()
        self.bind("<space>", lambda _e: self.random_sample())
        self.bind("<Left>", lambda _e: self.step_sample(-1))
        self.bind("<Right>", lambda _e: self.step_sample(1))

        # Pre-load dataset paths in the background if available
        threading.Thread(target=self._init_dataset_async, daemon=True).start()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        # Top toolbar
        bar = ttk.Frame(self, padding=(10, 8))
        bar.pack(fill="x")

        ttk.Button(bar, text="Open Image...", command=self.open_image).pack(side="left", padx=(0, 6))
        self.btn_prev = ttk.Button(bar, text="< Prev", command=lambda: self.step_sample(-1), state="disabled")
        self.btn_prev.pack(side="left", padx=2)
        self.btn_rand = ttk.Button(bar, text="Random Sample", command=self.random_sample, state="disabled")
        self.btn_rand.pack(side="left", padx=2)
        self.btn_next = ttk.Button(bar, text="Next >", command=lambda: self.step_sample(1), state="disabled")
        self.btn_next.pack(side="left", padx=(2, 12))

        ttk.Label(bar, text="View:").pack(side="left")
        for mode in ("Detected", "Original", "Color Mask", "Canny Edges"):
            ttk.Radiobutton(
                bar, text=mode, value=mode, variable=self.view_var, command=self.refresh_canvas
            ).pack(side="left", padx=4)

        self.btn_save = ttk.Button(bar, text="Save Result...", command=self.save_result, state="disabled")
        self.btn_save.pack(side="right")

        # Main split area
        main = ttk.Frame(self, padding=(10, 0, 10, 6))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        # Left: image canvas
        canvas_frame = ttk.Frame(main, relief="sunken", borderwidth=1)
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.canvas = tk.Canvas(canvas_frame, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Right: compact sidebar (settings + detections table)
        side = ttk.Frame(main, width=320)
        side.grid(row=0, column=1, sticky="nsew")
        side.grid_propagate(False)
        side.rowconfigure(1, weight=1)
        side.columnconfigure(0, weight=1)

        cfg = ttk.LabelFrame(side, text="Detection Settings", padding=10)
        cfg.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        cfg.columnconfigure(1, weight=1)

        ttk.Label(cfg, text="Pipeline:").grid(row=0, column=0, sticky="w", pady=3)
        pipe_cb = ttk.Combobox(
            cfg, textvariable=self.pipeline_var, values=("dataset", "legacy"), state="readonly", width=16
        )
        pipe_cb.grid(row=0, column=1, sticky="ew", pady=3)
        pipe_cb.bind("<<ComboboxSelected>>", lambda _e: self.run_detection())

        self.chk_verify = ttk.Checkbutton(
            cfg, text="Enable Verification Step", variable=self.verify_var, command=self.run_detection
        )
        self.chk_verify.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 6))

        ttk.Button(cfg, text="Re-run Detection", command=self.run_detection).grid(
            row=2, column=0, columnspan=2, sticky="ew"
        )

        det_box = ttk.LabelFrame(side, text="Detected Signs", padding=8)
        det_box.grid(row=1, column=0, sticky="nsew")
        det_box.rowconfigure(0, weight=1)
        det_box.columnconfigure(0, weight=1)

        cols = ("id", "type", "color", "shape", "score")
        self.tree = ttk.Treeview(det_box, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("id", text="#")
        self.tree.heading("type", text="Type")
        self.tree.heading("color", text="Color")
        self.tree.heading("shape", text="Shape")
        self.tree.heading("score", text="Score")
        self.tree.column("id", width=28, anchor="center", stretch=False)
        self.tree.column("type", width=105, anchor="w")
        self.tree.column("color", width=55, anchor="center")
        self.tree.column("shape", width=65, anchor="center")
        self.tree.column("score", width=48, anchor="center")
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        sb = ttk.Scrollbar(det_box, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)

        # Status bar
        status = ttk.Label(self, textvariable=self.status_var, relief="sunken", anchor="w", padding=(8, 4))
        status.pack(fill="x", side="bottom")

    # ------------------------------------------------------------ dataset
    def _init_dataset_async(self):
        try:
            from dataset import download_dataset, load_images
            cache_root = Path.home() / ".cache/kagglehub/datasets/barzansaeedpour/traffic-sign-detection/versions"
            versions = sorted(cache_root.iterdir()) if cache_root.exists() else []
            path = versions[-1] if versions else download_dataset()
            imgs = sorted(load_images(path))
            self._safe_after(lambda: self._on_dataset_ready(imgs))
        except Exception as exc:
            msg = f"Dataset not loaded ({exc}). Use 'Open Image...' to select a file."
            self._safe_after(lambda: self.status_var.set(msg))

    def _safe_after(self, fn):
        try:
            self.after(0, fn)
        except (RuntimeError, tk.TclError):
            pass

    def _on_dataset_ready(self, imgs):
        self.dataset_images = imgs
        if imgs:
            for btn in (self.btn_prev, self.btn_rand, self.btn_next):
                btn.configure(state="normal")
            if self.current_bgr is None:
                self.random_sample()
        else:
            self.status_var.set("Dataset folder is empty. Use 'Open Image...' to select a file.")

    def random_sample(self):
        if not self.dataset_images:
            return
        self.dataset_index = random.randrange(len(self.dataset_images))
        self._load_path(self.dataset_images[self.dataset_index])

    def step_sample(self, delta):
        if not self.dataset_images:
            return
        if self.dataset_index < 0:
            self.dataset_index = 0
        else:
            self.dataset_index = (self.dataset_index + delta) % len(self.dataset_images)
        self._load_path(self.dataset_images[self.dataset_index])

    # ------------------------------------------------------------ image IO
    def open_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Traffic Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if file_path:
            self._load_path(Path(file_path))

    def _load_path(self, path: Path):
        img = cv2.imread(str(path))
        if img is None:
            messagebox.showerror("Load Error", f"Could not read image:\n{path}")
            return
        self.current_path = path
        self.current_bgr = img
        self.selected_idx = None
        self.btn_save.configure(state="normal")
        self.run_detection()

    def save_result(self):
        if self.current_bgr is None:
            return
        vis = self._get_display_bgr()
        default_name = f"{self.current_path.stem}_detected.jpg" if self.current_path else "detected.jpg"
        out_path = filedialog.asksaveasfilename(
            title="Save Result Image",
            initialfile=default_name,
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        )
        if out_path:
            cv2.imwrite(out_path, vis)
            self.status_var.set(f"Saved result to {out_path}")

    # ---------------------------------------------------------- detection
    def run_detection(self):
        if self.current_bgr is None:
            return
        pipeline = self.pipeline_var.get()
        self.chk_verify.configure(state="normal" if pipeline == "dataset" else "disabled")

        local_params = dict(detection.PARAMS)
        local_params["pipeline"] = pipeline
        SIGN_PARAMS["use_verification"] = bool(self.verify_var.get())

        t0 = time.perf_counter()
        self.detections, self.mask, self.edges = detection.detect_signs(
            self.current_bgr, params=local_params
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.selected_idx = None

        self._populate_tree()
        self.refresh_canvas()

        h, w = self.current_bgr.shape[:2]
        name = self.current_path.name if self.current_path else "image"
        self.status_var.set(
            f"{name} ({w}x{h})  |  Pipeline: {pipeline}  |  "
            f"Found: {len(self.detections)} sign(s)  |  {elapsed_ms:.0f} ms"
        )

    def _populate_tree(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        for i, det in enumerate(self.detections):
            score = det.get("score")
            self.tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    i + 1,
                    det.get("sign_type") or "-",
                    det.get("color", "-"),
                    det.get("shape", "-"),
                    f"{score:.2f}" if score is not None else "-",
                ),
            )

    def _on_tree_select(self, _event):
        sel = self.tree.selection()
        self.selected_idx = int(sel[0]) if sel else None
        self.refresh_canvas()

    # ------------------------------------------------------------ rendering
    def _get_display_bgr(self):
        mode = self.view_var.get()
        if mode == "Original" or self.mask is None or self.edges is None:
            return self.current_bgr
        if mode == "Color Mask":
            return cv2.cvtColor(self.mask, cv2.COLOR_GRAY2BGR)
        if mode == "Canny Edges":
            return cv2.cvtColor(self.edges, cv2.COLOR_GRAY2BGR)
        return _draw_overlay(self.current_bgr, self.detections, self.selected_idx)

    def _on_canvas_resize(self, _event):
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(60, self.refresh_canvas)

    def refresh_canvas(self):
        if self.current_bgr is None:
            return
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        if cw < 10 or ch < 10:
            return

        bgr = self._get_display_bgr()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))

        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")


if __name__ == "__main__":
    app = TrafficSignApp()
    app.mainloop()
