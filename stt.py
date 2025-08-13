#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple Audio Transcriber GUI (Google API) v2
- A simplified and user-friendly version of the audio pipeline.
- Converts any audio to WAV (16 kHz, mono, 16-bit) [parallel]
- Splits into N-minute segments.
- Transcribes segments to text using Google SpeechRecognition (online) [parallel].
- Concatenates texts into one file.
- Log now shows a preview of the transcribed text.

Requirements:
  pip install customtkinter SpeechRecognition pydub
  (and install ffmpeg in your OS PATH)
"""
import os
import sys
import threading
import time
import re
from pathlib import Path
from typing import List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- GUI Library ---
import customtkinter as ctk
from tkinter import filedialog, messagebox

# --- Audio and Speech Recognition Libraries ---
from pydub import AudioSegment
import speech_recognition as sr
import http.client

# --- Utility Functions ---

def ensure_dir(p: Path):
    """Creates a directory if it doesn't exist."""
    p.mkdir(parents=True, exist_ok=True)

def natural_key(s: str):
    """Sorts strings with numbers in a natural way (e.g., 1, 2, 10)."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def collect_inputs(input_path: Path) -> List[Path]:
    """Collects all audio files from a given file or directory."""
    if input_path.is_file():
        return [input_path]
    
    allowed_ext = {'.mp3', '.m4a', '.flac', '.wav', '.aac', '.ogg', '.wma'}
    files = [p for p in input_path.glob("**/*") if p.is_file() and p.suffix.lower() in allowed_ext]
    return files

# --- Core Processing Functions ---

def _convert_one(src: Path, dst: Path) -> Tuple[Path, bool, str]:
    """Worker function to convert a single audio file to WAV."""
    if dst.exists():
        return (dst, True, "skip")
    try:
        audio = AudioSegment.from_file(src)
        audio = audio.set_frame_rate(16000)  # Required for Google API
        audio = audio.set_channels(1)       # Required for Google API
        audio = audio.set_sample_width(2)   # 16-bit PCM
        audio.export(dst, format="wav")
        return (dst, True, "ok")
    except Exception as e:
        return (dst, False, f"{e}")

def convert_any_to_wav_parallel(ui, inputs: List[Path], out_dir: Path) -> List[Path]:
    """Converts multiple audio files to WAV in parallel."""
    ensure_dir(out_dir)
    out_files = []
    futures = []
    total = len(inputs)
    done = 0
    workers = max(1, os.cpu_count() // 2) # Sensible default for workers

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for src in inputs:
            dst = out_dir / (src.stem + ".wav")
            futures.append(ex.submit(_convert_one, src, dst))
        
        for fut in as_completed(futures):
            dst, ok, status = fut.result()
            done += 1
            ui.set_progress(int(done/total*50), f"Converting {done}/{total}...") # Conversion is 0-50% of progress
            if ok and status == "ok":
                ui.log(f"Converted: {dst.name}")
                out_files.append(dst)
            elif ok and status == "skip":
                ui.log(f"Skip existing: {dst.name}")
                out_files.append(dst)
            else:
                ui.log(f"[ERROR] Convert failed: {dst.name} -> {status}")
    
    ui.set_progress(50, "Conversion complete.")
    return out_files

def split_wav_files(ui, wavs: List[Path], out_dir: Path, segment_ms: int) -> List[Path]:
    """Splits WAV files into smaller segments."""
    ensure_dir(out_dir)
    written = []
    counter = 1
    total = len(wavs)
    for i, wav in enumerate(sorted(wavs, key=lambda p: natural_key(p.name)), start=1):
        ui.log(f"Splitting file {i}/{total}: {wav.name}")
        try:
            audio = AudioSegment.from_wav(wav)
            for start in range(0, len(audio), segment_ms):
                chunk = audio[start:start+segment_ms]
                dst = out_dir / f"{counter:04d}.wav"
                chunk.export(dst, format="wav")
                written.append(dst)
                counter += 1
        except Exception as e:
            ui.log(f"[ERROR] Cannot read WAV: {wav} -> {e}")
            continue
            
    ui.log(f"Created {len(written)} segments.")
    return written

def _transcribe_one_google(wav: Path, txt_path: Path, language: str) -> Tuple[str, Optional[str]]:
    """
    Worker function to transcribe a single segment using Google API.
    Returns a tuple of (status, transcribed_text).
    """
    r = sr.Recognizer()
    retries = 3
    backoff = 1.5
    attempt = 0
    while attempt < retries:
        try:
            with sr.AudioFile(str(wav)) as source:
                audio_data = r.record(source)
            text = r.recognize_google(audio_data, language=language)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)
            # --- MODIFIED: Return text along with status ---
            return ("ok", text)
        except sr.UnknownValueError:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("")
            # --- MODIFIED: Return consistent tuple format ---
            return ("unrecognized", None)
        except (sr.RequestError, http.client.IncompleteRead) as e:
            attempt += 1
            if attempt >= retries:
                # --- MODIFIED: Return consistent tuple format ---
                return (f"request_failed: {e}", None)
            time.sleep(backoff * attempt)
        except Exception as e:
            # --- MODIFIED: Return consistent tuple format ---
            return (f"error: {e}", None)
    # --- MODIFIED: Return consistent tuple format ---
    return ("max_retries_exceeded", None)


def transcribe_google_parallel(ui, seg_dir: Path, text_dir: Path, language: str):
    """Transcribes multiple segments in parallel."""
    ensure_dir(text_dir)
    files = sorted([f for f in seg_dir.glob("*.wav")], key=lambda p: natural_key(p.name))
    total = len(files)
    if total == 0:
        ui.log("No segments to transcribe.")
        return

    targets = []
    for idx, wav in enumerate(files):
        txt_path = text_dir / f"{idx+1:04d}.txt"
        if txt_path.exists() and txt_path.stat().st_size > 0:
            ui.log(f"Skip existing text: {txt_path.name}")
            continue
        targets.append((wav, txt_path))

    if not targets:
        ui.log("All text files already exist. Nothing to transcribe.")
        return
        
    workers = 8 # Higher worker count for I/O bound tasks
    ui.log(f"Transcribing {len(targets)} segments with {workers} workers...")
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        future_map = {ex.submit(_transcribe_one_google, wav, txt_path, language): (wav, txt_path) for wav, txt_path in targets}
        
        for fut in as_completed(future_map):
            wav, txt_path = future_map[fut]
            # --- MODIFIED: Unpack tuple with status and text ---
            status, transcribed_text = fut.result()
            done += 1
            progress = 50 + int(done/len(targets)*50)
            ui.set_progress(progress, f"Transcribing {done}/{len(targets)}...")
            
            # --- MODIFIED: Log with a preview of the transcribed text ---
            if status == "ok" and transcribed_text is not None:
                preview = (transcribed_text[:60] + '...') if len(transcribed_text) > 30 else transcribed_text
                ui.log(f"OK: {txt_path.name} -> \"{preview}\"")
            elif status == "unrecognized":
                ui.log(f"Unrecognized speech: {wav.name}")
            else:
                ui.log(f"[ERROR] {txt_path.name}: {status}")

def concat_texts(ui, text_dir: Path, output_file: Path):
    """Combines all transcribed text files into a single file."""
    texts = sorted([f for f in text_dir.glob("*.txt")], key=lambda p: natural_key(p.name))
    
    with open(output_file, "w", encoding="utf-8") as out:
        for t in texts:
            if t.stat().st_size > 0:
                with open(t, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read().strip()
                    out.write(content + "\n")
    
    ui.log("-" * 20)
    ui.log(f"SUCCESS! Combined text saved to: {output_file}")


# --- GUI Application Class ---

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        # --- Window Setup ---
        self.title("โปรแกรมถอดเสียง (Google API) by hs6uej@gmail.com")
        self.geometry("700x750")
        self.resizable(False, False)
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.grid_columnconfigure(0, weight=1)

        # --- Class variables ---
        self.stop_flag = threading.Event()
        self.log_queue = []
        self.after(100, self.flush_log)

        # --- Language mapping ---
        self.lang_map = {
            "ภาษาไทย": "th-TH",
            "English (US)": "en-US",
            "English (UK)": "en-GB",
            "日本語": "ja-JP",
            "中文 (简体)": "zh-CN"
        }

        # --- Widgets ---
        
        # 1. File Selection Frame
        self.file_frame = ctk.CTkFrame(self)
        self.file_frame.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        self.file_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(self.file_frame, text="1. เลือกไฟล์เสียง หรือ โฟลเดอร์", font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=0, columnspan=3, padx=10, pady=(10, 5), sticky="w")
        
        self.input_var = ctk.StringVar()
        self.input_entry = ctk.CTkEntry(self.file_frame, textvariable=self.input_var, height=35)
        self.input_entry.grid(row=1, column=0, columnspan=2, padx=10, pady=5, sticky="ew")
        ctk.CTkButton(self.file_frame, text="Browse...", command=self.browse_input, width=100, height=35).grid(row=1, column=2, padx=(0, 10), pady=5)

        ctk.CTkLabel(self.file_frame, text="2. เลือกที่เก็บไฟล์ผลลัพธ์ (.txt)", font=ctk.CTkFont(size=14, weight="bold")).grid(row=2, column=0, columnspan=3, padx=10, pady=(10, 5), sticky="w")
        self.output_var = ctk.StringVar()
        self.output_entry = ctk.CTkEntry(self.file_frame, textvariable=self.output_var, height=35)
        self.output_entry.grid(row=3, column=0, columnspan=2, padx=10, pady=(5, 10), sticky="ew")
        ctk.CTkButton(self.file_frame, text="Save As...", command=self.save_output, width=100, height=35).grid(row=3, column=2, padx=(0, 10), pady=(5, 10))


        # 2. Settings Frame
        self.settings_frame = ctk.CTkFrame(self)
        self.settings_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.settings_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(self.settings_frame, text="3. ตั้งค่าการถอดเสียง", font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 5), sticky="w")
        
        ctk.CTkLabel(self.settings_frame, text="ภาษาของเสียง:").grid(row=1, column=0, padx=10, pady=10, sticky="w")
        self.language_var = ctk.StringVar(value="ภาษาไทย")
        self.lang_menu = ctk.CTkOptionMenu(self.settings_frame, variable=self.language_var, values=list(self.lang_map.keys()), height=35)
        self.lang_menu.grid(row=1, column=1, padx=10, pady=10, sticky="w")

        ctk.CTkLabel(self.settings_frame, text="ความยาวคลิปย่อย (นาที):").grid(row=2, column=0, padx=10, pady=10, sticky="w")
        self.segment_min_var = ctk.StringVar(value="3")
        self.seg_menu = ctk.CTkOptionMenu(self.settings_frame, variable=self.segment_min_var, values=[str(i) for i in range(1, 11)], height=35)
        self.seg_menu.grid(row=2, column=1, padx=10, pady=10, sticky="w")

        # 3. Action Frame
        self.action_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.action_frame.grid(row=2, column=0, padx=20, pady=10, sticky="ew")
        
        self.start_btn = ctk.CTkButton(self.action_frame, text="เริ่มถอดเสียง", command=self.start_pipeline, height=40, font=ctk.CTkFont(size=14, weight="bold"))
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(0, 5))
        
        self.stop_btn = ctk.CTkButton(self.action_frame, text="หยุด", command=self.stop_pipeline, height=40, state="disabled", fg_color="#D32F2F", hover_color="#B71C1C")
        self.stop_btn.pack(side="right", expand=True, fill="x", padx=(5, 0))

        # 4. Progress and Log Frame
        self.progress_frame = ctk.CTkFrame(self)
        self.progress_frame.grid(row=3, column=0, padx=20, pady=10, sticky="ew")
        self.progress_frame.grid_columnconfigure(0, weight=1)

        self.progress = ctk.CTkProgressBar(self.progress_frame, height=10)
        self.progress.set(0)
        self.progress.grid(row=0, column=0, padx=10, pady=(10, 5), sticky="ew")
        
        self.progress_label = ctk.CTkLabel(self.progress_frame, text="Idle")
        self.progress_label.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(self, text="Log:", font=ctk.CTkFont(size=14, weight="bold")).grid(row=4, column=0, padx=20, pady=(10,0), sticky="w")
        self.log_textbox = ctk.CTkTextbox(self, height=200, state="disabled", wrap="word")
        self.log_textbox.grid(row=5, column=0, padx=20, pady=(5, 20), sticky="nsew")

    # --- GUI Methods ---

    def set_progress(self, value: int, label: str):
        """Thread-safe method to update the progress bar and label."""
        def _apply():
            self.progress.set(max(0, min(100, value)) / 100.0)
            self.progress_label.configure(text=label)
        self.after(0, _apply)

    def log(self, msg: str):
        """Thread-safe method to add a message to the log queue."""
        self.log_queue.append(msg)

    def flush_log(self):
        """Periodically updates the log textbox from the main GUI thread."""
        if self.log_queue:
            self.log_textbox.configure(state="normal")
            while self.log_queue:
                self.log_textbox.insert("end", self.log_queue.pop(0) + "\n")
            self.log_textbox.see("end")
            self.log_textbox.configure(state="disabled")
        self.after(100, self.flush_log)

    def browse_input(self):
        """Opens dialog to select an input file or folder."""
        path = filedialog.askdirectory(title="เลือกโฟลเดอร์ที่มีไฟล์เสียง")
        if not path:
             path = filedialog.askopenfilename(title="หรือเลือกไฟล์เสียงไฟล์เดียว")
        if path:
            self.input_var.set(path)
            # Suggest an output file name based on input
            if not self.output_var.get():
                p = Path(path)
                output_name = p.stem if p.is_file() else p.name
                self.output_var.set(str(Path.cwd() / f"{output_name}_result.txt"))

    def save_output(self):
        """Opens dialog to select the output text file path."""
        path = filedialog.asksaveasfilename(
            title="เลือกที่เก็บไฟล์ผลลัพธ์",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")]
        )
        if path:
            self.output_var.set(path)

    def start_pipeline(self):
        if not self.input_var.get() or not self.output_var.get():
            messagebox.showwarning("ข้อมูลไม่ครบ", "กรุณาเลือกไฟล์ต้นทางและที่เก็บผลลัพธ์")
            return
            
        self.stop_flag.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        
        # Clear log
        self.log_textbox.configure(state="normal")
        self.log_textbox.delete("1.0", "end")
        self.log_textbox.configure(state="disabled")

        t = threading.Thread(target=self.run_pipeline, daemon=True)
        t.start()

    def stop_pipeline(self):
        self.stop_flag.set()
        self.log(">>> กำลังส่งสัญญาณหยุด... โปรแกรมจะหยุดหลังจบขั้นตอนปัจจุบัน <<<")

    def run_pipeline(self):
        try:
            # --- Get parameters from GUI ---
            input_path = Path(self.input_var.get())
            output_file = Path(self.output_var.get())
            language_key = self.language_var.get()
            language_code = self.lang_map[language_key]
            segment_min = int(self.segment_min_var.get())
            segment_ms = segment_min * 60 * 1000
            
            # --- Setup working directories ---
            workdir = Path.cwd() / "audio_pipeline_work"
            wav_dir = workdir / "1_converted_wav"
            seg_dir = workdir / "2_segmented_wav"
            text_dir = workdir / "3_transcribed_text"
            ensure_dir(workdir)

            if not input_path.exists():
                messagebox.showerror("ผิดพลาด", f"ไม่พบไฟล์หรือโฟลเดอร์: {input_path}")
                return

            self.log("="*20)
            self.log("เริ่มต้นกระบวนการถอดเสียง")
            self.log(f"Input: {input_path}")
            self.log(f"Output: {output_file}")
            self.log(f"Language: {language_code}")
            self.log("="*20)

            # --- Step 1: Collect Inputs ---
            self.log("กำลังรวบรวมไฟล์เสียง...")
            in_files = collect_inputs(input_path)
            self.log(f"พบ {len(in_files)} ไฟล์เสียงที่รองรับ")
            if not in_files:
                self.log("ไม่พบไฟล์เสียงที่สามารถประมวลผลได้")
                return
            if self.stop_flag.is_set(): return

            # --- Step 2: Convert to WAV ---
            self.set_progress(0, "Starting conversion...")
            self.log("\n--- ขั้นตอนที่ 1: กำลังแปลงไฟล์เป็น WAV ---")
            wavs = convert_any_to_wav_parallel(self, in_files, wav_dir)
            if not wavs:
                self.log("ไม่สามารถแปลงไฟล์เป็น WAV ได้ - หยุดการทำงาน")
                return
            if self.stop_flag.is_set(): return

            # --- Step 3: Split WAVs ---
            self.log(f"\n--- ขั้นตอนที่ 2: กำลังแบ่งไฟล์เป็นคลิปย่อย (ยาว {segment_min} นาที) ---")
            seg_files = split_wav_files(self, wavs, seg_dir, segment_ms)
            if not seg_files:
                self.log("ไม่สามารถแบ่งไฟล์ได้ - หยุดการทำงาน")
                return
            if self.stop_flag.is_set(): return

            # --- Step 4: Transcribe Segments ---
            self.set_progress(50, "Starting transcription...")
            self.log("\n--- ขั้นตอนที่ 3: กำลังถอดเสียงด้วย Google API (ต้องต่อเน็ต) ---")
            transcribe_google_parallel(self, seg_dir, text_dir, language=language_code)
            if self.stop_flag.is_set(): return

            # --- Step 5: Concatenate Texts ---
            self.log("\n--- ขั้นตอนที่ 4: กำลังรวมผลลัพธ์เป็นไฟล์เดียว ---")
            concat_texts(self, text_dir, output_file)

            self.set_progress(100, "เสร็จสมบูรณ์!")
            messagebox.showinfo("สำเร็จ", f"การถอดเสียงเสร็จสมบูรณ์!\nผลลัพธ์ถูกบันทึกที่:\n{output_file}")

        except Exception as e:
            self.log(f"\n!!! เกิดข้อผิดพลาดร้ายแรง: {e} !!!")
            messagebox.showerror("เกิดข้อผิดพลาด", str(e))
        finally:
            self.set_progress(0, "Idle")
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")

# --- Main execution ---
if __name__ == "__main__":
    app = App()
    app.mainloop()