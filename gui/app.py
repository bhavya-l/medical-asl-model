"""Run from the repository root with: python -m gui.app"""

from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from asl_pipeline.confidence import ConfidencePredictor
from asl_pipeline.config import SETTINGS
from asl_pipeline.extract import extract_one


class RankedPredictor(ConfidencePredictor):
    def decision(self, scores, inputs):
        result = super().decision(scores, inputs)
        result["top_three"] = []
        if inputs["landmark_mask"].any():
            result["top_three"] = [
                (self.checkpoint["label_order"][int(index)], float(scores[index]))
                for index in np.argsort(-scores, kind="stable")[:3]
            ]
        return result


class Demo:
    def __init__(self, root):
        self.root = root
        self.camera = None
        self.predictor = None
        self.frames = []
        self.state = "loading"
        self.messages = Queue()
        root.title("Medical ASL Demo")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)

        panel = ttk.Frame(root, padding=20)
        panel.grid()
        ttk.Label(panel, text="Medical ASL Demo", font=("Helvetica", 22, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(panel, text="Sign one word. Keep your face, shoulders, and both hands visible.").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(6, 16))
        self.preview = tk.Label(panel, background="#20252b", width=640, height=480)
        self.photo = tk.PhotoImage(width=640, height=480)
        self.preview.configure(image=self.photo)
        self.preview.grid(row=2, column=0)

        result_panel = ttk.Frame(panel, padding=(20, 0), width=260, height=480)
        result_panel.grid(row=2, column=1, sticky="nsew")
        result_panel.grid_propagate(False)
        ttk.Label(result_panel, text="Result", font=("Helvetica", 16, "bold")).grid(sticky="w")
        self.result = tk.StringVar(value="Record a sign to begin.")
        ttk.Label(result_panel, textvariable=self.result, wraplength=220,
                  font=("Helvetica", 18)).grid(sticky="w", pady=24)
        self.confirm = ttk.Button(result_panel, text="Confirm", command=self.confirm_sign, state="disabled")
        self.confirm.grid(sticky="ew", pady=4)
        self.again = ttk.Button(result_panel, text="Try again", command=self.reset, state="disabled")
        self.again.grid(sticky="ew", pady=4)
        ttk.Label(result_panel, text="Top 3 choices", font=("Helvetica", 14, "bold")).grid(
            sticky="w", pady=(20, 8))
        self.rankings = tk.StringVar(value="—")
        ttk.Label(result_panel, textvariable=self.rankings, wraplength=220,
                  font=("Helvetica", 12), justify="left").grid(sticky="w")

        controls = ttk.Frame(panel)
        controls.grid(row=3, column=0, sticky="w", pady=12)
        self.record = ttk.Button(controls, text="Start recording", command=self.toggle_record, state="disabled")
        self.record.grid(row=0, column=0, padx=(0, 12))
        self.recognize = ttk.Button(controls, text="Recognize sign", command=self.recognize_sign, state="disabled")
        self.recognize.grid(row=0, column=1)
        self.status = tk.StringVar(value="Loading model…")
        ttk.Label(panel, textvariable=self.status, wraplength=900).grid(
            row=4, column=0, columnspan=2, sticky="w")
        Thread(target=self.load_predictor, daemon=True).start()
        root.after(50, self.poll_messages)
        root.after(50, self.update_camera)

    def load_predictor(self):
        try:
            self.messages.put(("loaded", RankedPredictor()))
        except Exception as exc:
            self.messages.put(("load_error", str(exc)))

    def open_camera(self):
        if self.camera is not None:
            self.camera.release()
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            self.camera_error()
            return
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.state = "ready"
        self.record.configure(state="normal")
        self.status.set("Ready — preview is mirrored. Record one sign, then stop.")

    def camera_error(self):
        self.state = "camera_error"
        self.frames = []
        self.record.configure(text="Start recording", state="disabled")
        self.recognize.configure(state="disabled")
        self.again.configure(text="Retry camera", state="normal")
        self.status.set("Camera unavailable. Allow camera access and close other camera apps, then retry.")

    def update_camera(self):
        if self.camera is not None and self.state in {"ready", "recording"}:
            ok, frame = self.camera.read()
            if not ok:
                self.camera.release()
                self.camera = None
                self.camera_error()
            else:
                now = monotonic()
                if self.state == "recording":
                    elapsed = now - self.started
                    if not self.frames or elapsed - self.frames[-1][0] >= 1 / SETTINGS["target_fps"]:
                        self.frames.append((elapsed, frame.copy()))
                    self.status.set(f"Recording: {elapsed:.1f}s / 10s — sign once, then stop.")
                    if elapsed >= 10:
                        self.stop_recording()
                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                height, width = rgb.shape[:2]
                scale = min(640 / width, 480 / height)
                rgb = cv2.resize(rgb, (round(width * scale), round(height * scale)))
                height, width = rgb.shape[:2]
                self.photo = tk.PhotoImage(data=f"P6\n{width} {height}\n255\n".encode() + rgb.tobytes(), format="PPM")
                self.preview.configure(image=self.photo)
        self.root.after(30, self.update_camera)

    def toggle_record(self):
        if self.state == "recording":
            self.stop_recording()
            return
        self.frames = []
        self.started = monotonic()
        self.state = "recording"
        self.result.set("Recording…")
        self.rankings.set("—")
        self.record.configure(text="Stop recording")
        self.confirm.configure(state="disabled")
        self.again.configure(state="disabled")
        self.recognize.configure(state="disabled")

    def stop_recording(self):
        self.state = "recorded"
        self.record.configure(text="Start recording", state="disabled")
        self.again.configure(text="Try again", state="normal")
        if len(self.frames) < 2:
            self.result.set("Try again")
            self.status.set("Recording was too short. Record the complete sign.")
            return
        self.result.set("Clip ready")
        self.status.set("Recording stopped. Recognize the sign or try again.")
        self.recognize.configure(state="normal")

    def recognize_sign(self):
        self.state = "processing"
        self.recognize.configure(state="disabled")
        self.again.configure(state="disabled")
        self.result.set("Processing…")
        self.status.set("Extracting landmarks and recognizing the sign…")
        Thread(target=self.process_clip, args=(self.frames,), daemon=True).start()

    def process_clip(self, frames):
        try:
            with TemporaryDirectory(prefix="medical_asl_") as directory:
                folder = Path(directory)
                (folder / "inputs").mkdir()
                height, width = frames[0][1].shape[:2]
                fps = SETTINGS["target_fps"]
                writer = cv2.VideoWriter(str(folder / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                         fps, (width, height))
                try:
                    if not writer.isOpened():
                        raise RuntimeError("Could not create the temporary camera recording.")
                    # Resample real capture times to the extractor's fixed video frame rate.
                    times = np.array([time for time, _ in frames])
                    times -= times[0]
                    for time in np.arange(0, times[-1] + 0.5 / fps, 1 / fps):
                        index = int(np.abs(times - time).argmin())
                        writer.write(frames[index][1])
                finally:
                    writer.release()
                row = dict(video_file="clip.avi", sample_id="clip", label_id=-1,
                           gloss="", asl_lex_code="", split="demo", signer_id="")
                extract_one(row, folder, folder)
                with np.load(folder / "inputs/clip.npz", allow_pickle=False) as arrays:
                    inputs = {key: arrays[key] for key in arrays.files}
                result = self.predictor.predict_clip(inputs)
            self.messages.put(("result", result))
        except Exception as exc:
            self.messages.put(("error", str(exc)))

    def poll_messages(self):
        try:
            kind, value = self.messages.get_nowait()
        except Empty:
            pass
        else:
            if kind == "loaded":
                self.predictor = value
                self.open_camera()
            elif kind == "load_error":
                self.result.set("Model unavailable")
                self.status.set(f"Could not load the model: {value}")
            else:
                self.state = "result"
                self.frames = []
                self.again.configure(state="normal")
                if kind == "result":
                    self.rankings.set("\n".join(
                        f"{rank}. {sign} — {confidence:.1%}"
                        for rank, (sign, confidence) in enumerate(value["top_three"], 1)
                    ) or "No usable landmarks detected.")
                if kind == "error":
                    self.rankings.set("—")
                    self.result.set("Could not process clip")
                    self.status.set(f"Try again. {value}")
                elif value["accepted"]:
                    self.sign = value["sign"]
                    self.result.set(f"Suggested sign:\n{self.sign}\n\nIs this correct?")
                    self.confirm.configure(state="normal")
                    self.status.set("Confirm the suggestion or try again.")
                else:
                    self.result.set("Try again")
                    self.status.set("No confident suggestion. Keep your hands and shoulders visible and record again.")
        self.root.after(50, self.poll_messages)

    def confirm_sign(self):
        self.result.set(f"Confirmed:\n{self.sign}")
        self.confirm.configure(state="disabled")
        self.again.configure(text="Next clip")
        self.status.set("Sign confirmed. Ready for the next clip.")

    def reset(self):
        self.frames = []
        self.result.set("Record a sign to begin.")
        self.rankings.set("—")
        self.confirm.configure(state="disabled")
        self.again.configure(text="Try again", state="disabled")
        self.recognize.configure(state="disabled")
        if self.camera is None:
            self.open_camera()
        else:
            self.state = "ready"
            self.record.configure(text="Start recording", state="normal")
            self.status.set("Ready — record one sign, then stop.")

    def close(self):
        if self.camera is not None:
            self.camera.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Demo(root)
    root.mainloop()
