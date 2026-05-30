# 🎬 Video Transcriber — Learning Roadmap

> **Build a GPU-accelerated video-to-text transcription tool from scratch.**
> This guide breaks down the entire project into bite-sized, mentor-guided tickets so you can learn by building — one piece at a time.

---

## 📖 Project Overview

### What Does This Project Do?

Video Transcriber takes any video file (MP4, MKV, AVI, etc.), extracts its audio, and converts the spoken words into text using **OpenAI's Whisper** speech-to-text model. It supports GPU acceleration for fast transcription, multiple output formats (plain text, subtitles, JSON), and can process entire folders of videos in batch mode.

### Key Features

| Feature | Description |
|---|---|
| 🎙️ **Speech-to-Text** | Converts spoken audio in videos to written transcripts |
| ⚡ **GPU Acceleration** | Uses NVIDIA CUDA GPUs for dramatically faster processing |
| 📁 **Batch Processing** | Transcribe entire folders of videos in one command |
| 🛡️ **Fault Tolerance** | Failed files don't stop the batch — errors are logged and skipped |
| 📝 **Multiple Formats** | Output as plain text (`.txt`), subtitles (`.srt`), or structured (`.json`) |
| 🌐 **Web Interface** | Beautiful Gradio-powered browser UI — no command line needed |
| 🖥️ **CLI Interface** | Powerful command-line tool for automation and scripting |
| 🌍 **Multi-Language** | Auto-detect or force any of 12+ languages |

### Technologies Used

| Technology | What It Does | Why We Use It |
|---|---|---|
| **Python 3.10+** | Programming language | Readable, vast ecosystem, Whisper's native language |
| **OpenAI Whisper** | Speech recognition model | State-of-the-art accuracy, open-source, multilingual |
| **PyTorch** | Deep learning framework | Powers Whisper, provides GPU acceleration via CUDA |
| **FFmpeg** | Audio/video processing toolkit | Industry standard for extracting audio from video containers |
| **Gradio** | Web UI framework | Quickly build interactive ML demos without frontend code |

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     VIDEO TRANSCRIBER                            │
├──────────────┬──────────────────────────────────────────────────┤
│  INTERFACES  │   CLI (main.py)  │  Web UI (app.py — Gradio)    │
├──────────────┼──────────────────┴──────────────────────────────┤
│  PROCESSING  │  BatchProcessor — orchestrates the pipeline      │
├──────────────┼─────────────────────────────────────────────────┤
│              │    ┌──────────┐   ┌────────────┐   ┌──────────┐ │
│   PIPELINE   │    │  Audio   │──▶│ Transcriber│──▶│  Output  │ │
│              │    │Extractor │   │  (Whisper)  │   │Formatter │ │
│              │    └──────────┘   └────────────┘   └──────────┘ │
├──────────────┼─────────────────────────────────────────────────┤
│  FOUNDATION  │  Config (settings, GPU detection)  │ File       │
│              │                                     │ Handler    │
└──────────────┴─────────────────────────────────────┴───────────┘
```

**Data flows from top to bottom:**

1. The user provides a video file through the **CLI** or **Web UI**
2. The **Audio Extractor** pulls the audio track out of the video using FFmpeg
3. The **Transcriber** feeds the audio into the Whisper AI model
4. The **Output Formatter** saves the results as text, subtitles, or JSON
5. The **Batch Processor** wraps this pipeline to handle multiple files with fault tolerance

---

## 📂 Project File Map

Understanding what each file does before you start building:

```
Video Transcriber/
├── requirements.txt                  # Python dependencies
├── video_transcriber/                # Core package (the engine)
│   ├── __init__.py                   # Package marker + version
│   ├── config.py                     # Settings, constants, GPU detection
│   ├── file_handler.py               # File validation & batch discovery
│   ├── audio_extractor.py            # FFmpeg audio extraction
│   ├── transcriber.py                # Whisper model loading & transcription
│   ├── output_formatter.py           # Save as TXT / SRT / JSON
│   └── batch_processor.py            # Batch orchestration & CSV reports
├── main.py                           # CLI entry point
├── app.py                            # Gradio web UI
└── output/                           # Default output directory
```

---

## 🗺️ Learning Roadmap

The tickets below are grouped into **milestones**. Complete them in order — each one builds on what came before.

---

## 🏁 Milestone 1: Project Setup & Foundations

> **Goal:** Get your development environment ready and understand the project's configuration layer.
>
> **What you'll achieve:** A working Python environment with all dependencies installed, a proper project structure, and a configuration module that detects your hardware.

---

### 🎫 PROJ-001 — Set Up the Development Environment

| Field | Details |
|---|---|
| **Difficulty** | 🟢 Beginner |
| **Est. Time** | 45–60 min |
| **Dependencies** | None |

**Goal (What you will build/learn):**
Create a Python virtual environment, install all required dependencies, and verify that FFmpeg is available on your system.

**Background (Why this matters):**
Every Python project should use a virtual environment to avoid version conflicts between projects. FFmpeg is an external tool that our project calls directly — it's not a Python package, so it's installed separately. Getting the environment right is the single most important step — everything else depends on it.

**Tasks (Step-by-step):**

1. Make sure you have **Python 3.10 or newer** installed. Open a terminal and run `python --version` to check.
2. Create a new project folder called `Video Transcriber`.
3. Inside that folder, create a virtual environment:
   ```
   python -m venv venv
   ```
4. Activate the virtual environment:
   - **Windows:** `venv\Scripts\activate`
   - **macOS/Linux:** `source venv/bin/activate`
5. Create a file called `requirements.txt` with these dependencies:
   ```
   openai-whisper
   torch
   gradio
   ```
6. Install the dependencies: `pip install -r requirements.txt`
7. Install **FFmpeg** on your system:
   - **Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH
   - **macOS:** `brew install ffmpeg`
   - **Linux:** `sudo apt install ffmpeg`
8. Verify FFmpeg is installed: `ffmpeg -version`

**Acceptance Criteria:**

- [ ] `python --version` shows 3.10+
- [ ] Virtual environment activates without errors
- [ ] `pip list` shows `openai-whisper`, `torch`, and `gradio` installed
- [ ] `ffmpeg -version` outputs version info
- [ ] `ffprobe -version` outputs version info (FFprobe comes bundled with FFmpeg)

**Hints:**
- If `torch` installation is very slow, you may need to install the CUDA-specific version. Visit [pytorch.org](https://pytorch.org/get-started/locally/) for the correct command for your system.
- If you have an NVIDIA GPU, make sure you install the CUDA-enabled version of PyTorch for GPU acceleration.

**⚠️ Common Mistakes:**
- Forgetting to activate the virtual environment before installing packages
- Installing FFmpeg but not adding it to your system's `PATH` variable
- Installing the CPU-only version of PyTorch when you have a CUDA-capable GPU

---

### 🎫 PROJ-002 — Create the Project Structure & Package

| Field | Details |
|---|---|
| **Difficulty** | 🟢 Beginner |
| **Est. Time** | 20–30 min |
| **Dependencies** | PROJ-001 |

**Goal (What you will build/learn):**
Create the project's folder structure and understand how Python packages work using `__init__.py`.

**Background (Why this matters):**
In Python, a folder becomes an importable _package_ when it contains an `__init__.py` file. This lets us write `from video_transcriber.config import ...` instead of dealing with messy file paths. Organizing code into packages is a fundamental skill for any Python project beyond a single script.

**Tasks:**

1. Inside your project folder, create a subfolder called `video_transcriber/`.
2. Inside `video_transcriber/`, create a file called `__init__.py` with:
   - A docstring describing the package (e.g., "GPU-accelerated video-to-text transcription engine")
   - A `__version__` variable set to `"1.0.0"`
3. Create an empty `output/` folder where transcription results will be saved.
4. Verify the package is importable by opening a Python shell and running:
   ```python
   from video_transcriber import __version__
   print(__version__)
   ```

**Acceptance Criteria:**

- [ ] Folder structure matches: `video_transcriber/__init__.py` exists
- [ ] `__init__.py` contains a docstring and `__version__`
- [ ] Importing `video_transcriber` in a Python shell works without errors

**Hints:**
- The `__init__.py` file can be very short — even just 2–3 lines. Its main purpose is to mark the folder as a package.
- The `__version__` string follows [Semantic Versioning](https://semver.org/) (MAJOR.MINOR.PATCH).

---

### 🎫 PROJ-003 — Build the Configuration Module

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1–1.5 hours |
| **Dependencies** | PROJ-002 |

**Goal (What you will build/learn):**
Create a centralized configuration file that stores all project constants and implements GPU hardware detection using PyTorch.

**Background (Why this matters):**
Hardcoding values (like file extensions or model names) scattered across multiple files is a maintenance nightmare. A single `config.py` acts as the "source of truth" for all settings. GPU detection is crucial because Whisper runs **5–10× faster** on a GPU compared to CPU — the user should be automatically routed to the best available hardware.

**Tasks:**

1. Create `video_transcriber/config.py`.
2. Add these constant groups:
   - **Supported video extensions:** a set containing `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.flv`, `.wmv`, `.m4v`
   - **Whisper model sizes:** a tuple of `"tiny"`, `"base"`, `"small"`, `"medium"`, `"large"` (ordered by quality, ascending)
   - **Default model:** `"base"` (good balance of speed and accuracy)
   - **Audio settings:** sample rate of 16,000 Hz and 1 channel (mono) — these are what Whisper expects
   - **Output defaults:** default output directory name and supported formats
   - **Language map:** a dictionary mapping friendly names (e.g., `"English"`) to ISO codes (e.g., `"en"`), including an `"Auto-detect": None` entry
3. Create a `detect_device()` function that:
   - Uses `torch.cuda.is_available()` to check for a GPU
   - Returns `"cuda"` if a GPU is found, otherwise `"cpu"`
   - Logs the GPU name and VRAM when detected
4. Create a `get_device_info()` function that returns a dictionary with:
   - `"device"`: either `"cuda"` or `"cpu"`
   - If CUDA: also include `"gpu_name"`, `"vram_gb"`, and `"cuda_version"`

**Acceptance Criteria:**

- [ ] All constants are defined and accessible via import
- [ ] `detect_device()` returns `"cuda"` or `"cpu"` correctly
- [ ] `get_device_info()` returns a dict with at least a `"device"` key
- [ ] Running `from video_transcriber.config import WHISPER_MODELS` works

**Hints:**
- Use `torch.cuda.get_device_name(0)` to get the GPU name.
- Use `torch.cuda.get_device_properties(0).total_memory` to get VRAM in bytes; divide by `1024 ** 3` to convert to GB.
- Use Python's `logging` module instead of `print()` — this is a library module, not a script.

**⚠️ Common Mistakes:**
- Using `print()` instead of `logging` in library code
- Forgetting that `torch.version.cuda` can be `None` on CPU-only installs
- Making the language map values strings like `""` instead of `None` for auto-detect

---

### 🧠 Milestone 1 Checkpoint

**Reflection Prompts:**
1. Why do we use a virtual environment instead of installing packages globally?
2. What's the difference between `"cuda"` and `"cpu"` as a device, and why does it matter for performance?
3. Why is 16,000 Hz the required sample rate for Whisper?
4. What does `__init__.py` do, and what happens if you delete it?

**Quiz:**
- Q: If `torch.cuda.is_available()` returns `False`, what does that tell you about the system?
  - A: Either no NVIDIA GPU is present, or the CUDA toolkit/drivers aren't properly installed.
- Q: Why is `SUPPORTED_VIDEO_EXTENSIONS` a set `{}` instead of a list `[]`?
  - A: Checking membership (`in`) on a set is O(1) — instant, regardless of size. On a list, it's O(n).

---

## 🏗️ Milestone 2: Input Handling & Validation

> **Goal:** Build a robust file validation system with custom exceptions and batch file discovery.
>
> **What you'll achieve:** A module that can validate individual video files, check for audio streams, and discover all video files in a directory.

---

### 🎫 PROJ-004 — Define Custom Exception Classes

| Field | Details |
|---|---|
| **Difficulty** | 🟢 Beginner |
| **Est. Time** | 30–45 min |
| **Dependencies** | PROJ-003 |

**Goal (What you will build/learn):**
Create custom exception classes that make error handling more descriptive and specific.

**Background (Why this matters):**
Python's built-in exceptions (`ValueError`, `RuntimeError`) are too generic. When your program catches an error, you want to know _exactly_ what went wrong. Custom exceptions like `UnsupportedFormatError` are self-documenting — the name alone tells you the problem. This is a professional coding pattern used in every production codebase.

**Tasks:**

1. Create `video_transcriber/file_handler.py`.
2. Define three custom exception classes, each inheriting from `Exception`:
   - `UnsupportedFormatError` — raised when a file has an extension not in our supported list
   - `CorruptedFileError` — raised when FFprobe can't read a file
   - `NoAudioStreamError` — raised when a video file has no audio track
3. Add a brief docstring to each class explaining when it's raised.

**Acceptance Criteria:**

- [ ] All three exceptions can be imported from `video_transcriber.file_handler`
- [ ] Each inherits from `Exception`
- [ ] Each has a docstring
- [ ] You can raise and catch them: `raise UnsupportedFormatError("test")`

**Hints:**
- Custom exceptions are typically just empty classes with a docstring — they don't need any methods.
- Example: `class MyError(Exception): """Raised when..."""`

---

### 🎫 PROJ-005 — Implement Single-File Validation

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1.5–2 hours |
| **Dependencies** | PROJ-004 |

**Goal (What you will build/learn):**
Build a `validate_file()` function that performs a comprehensive multi-step validation on a video file: checking existence, extension, container integrity (via FFprobe), and audio stream presence.

**Background (Why this matters):**
Garbage in, garbage out. If we feed a corrupted file or a video with no audio to Whisper, it will either crash or produce nonsense. Validating _before_ processing saves the user time and gives them a clear, actionable error message. You'll also learn how to call external command-line tools (FFprobe) from Python using `subprocess`.

**Tasks:**

1. In `file_handler.py`, create a helper function `_check_ffmpeg_installed()` that:
   - Tries running `ffmpeg -version` and `ffprobe -version` via `subprocess.run()`
   - Raises `RuntimeError` with a helpful message if either tool is not found
2. Create a `validate_file(path)` function that performs these checks **in order**:
   - **Step 1:** Resolve the path and check if the file exists → raise `FileNotFoundError` if not
   - **Step 2:** Check if the file extension is in `SUPPORTED_VIDEO_EXTENSIONS` → raise `UnsupportedFormatError` if not
   - **Step 3:** Call `_check_ffmpeg_installed()` to verify FFmpeg is available
   - **Step 4:** Run FFprobe to check the container is readable (use `-show_entries format=duration`) → raise `CorruptedFileError` if FFprobe fails
   - **Step 5:** Run FFprobe with `-select_streams a` to check for an audio stream → raise `NoAudioStreamError` if no audio output
   - Return the resolved `Path` on success

**Acceptance Criteria:**

- [ ] Non-existent file → `FileNotFoundError`
- [ ] `.docx` file → `UnsupportedFormatError`
- [ ] Valid `.mp4` file → returns a `Path` object
- [ ] Video without audio → `NoAudioStreamError`
- [ ] All FFprobe calls use `capture_output=True` (don't spam the terminal)

**Hints:**
- Use `subprocess.run([...], capture_output=True, text=True)` — `text=True` gives you string output instead of bytes.
- `Path.resolve()` converts relative paths to absolute ones.
- `path.suffix.lower()` gives you the file extension in lowercase.
- For the audio stream check, look at whether `stdout.strip()` is empty.

**⚠️ Common Mistakes:**
- Forgetting to import `SUPPORTED_VIDEO_EXTENSIONS` from `config.py`
- Not handling the case where FFprobe itself isn't installed (leads to cryptic `FileNotFoundError`)
- Using `check=True` in subprocess when you want to inspect the return code yourself

---

### 🎫 PROJ-006 — Implement Batch File Discovery

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1–1.5 hours |
| **Dependencies** | PROJ-005 |

**Goal (What you will build/learn):**
Build a `discover_files()` function that handles both single-file and directory inputs, recursively finding and validating all video files.

**Background (Why this matters):**
Users should be able to point the tool at a folder and have it automatically process every video inside — including subfolders. This is the foundation for batch processing. You'll also learn about Python's `Path.rglob()` for recursive file searching and how to gracefully skip problematic files without crashing.

**Tasks:**

1. In `file_handler.py`, create `discover_files(path)` that:
   - **If path is a file:** validate it and return it in a single-item list `[validate_file(path)]`
   - **If path is a directory:**
     - Use `path.rglob("*")` to find all files recursively
     - Filter to only files whose extension is in `SUPPORTED_VIDEO_EXTENSIONS`
     - Sort the list by filename for predictable ordering
     - Validate each file individually inside a try/except block
     - If a file fails validation with `CorruptedFileError` or `NoAudioStreamError`, log a warning and skip it
     - If _all_ files are corrupted/skipped, raise `FileNotFoundError`
     - Return the list of successfully validated paths
   - **If path doesn't exist:** raise `FileNotFoundError`

**Acceptance Criteria:**

- [ ] Single file path → returns `[Path]` (validated)
- [ ] Directory with 3 valid videos → returns sorted list of 3 `Path` objects
- [ ] Directory with 2 valid + 1 corrupted → returns list of 2, logs a warning
- [ ] Empty directory → raises `FileNotFoundError`
- [ ] Non-existent path → raises `FileNotFoundError`

**Hints:**
- `rglob("*")` returns everything; you filter by checking `.suffix.lower()` against the set.
- Use `sorted()` with the generator expression for clean code.
- Wrap individual file validation in try/except so one bad file doesn't kill the batch.

**📝 Alternative Approach:**
Instead of `rglob("*")` with manual filtering, you could loop through each extension: `for ext in SUPPORTED_VIDEO_EXTENSIONS: path.rglob(f"*{ext}")`. The approach in the task is simpler, but the per-extension approach can be slightly faster on large directory trees.

---

### 🧠 Milestone 2 Checkpoint

**Reflection Prompts:**
1. Why do we validate files _before_ processing them instead of just catching errors during transcription?
2. What's the benefit of custom exceptions over using generic `Exception`?
3. Why do we use `subprocess` to call FFprobe instead of a Python FFmpeg library?
4. What does `Path.resolve()` do and why is it important?

**Quiz:**
- Q: What happens if a user passes a folder with 100 videos and video #3 is corrupted?
  - A: Videos 1–2, 4–100 still get processed. Video 3 is logged as a warning and skipped.
- Q: Why do we check for an audio stream separately from the container check?
  - A: A video file can be a perfectly valid container (not corrupted) but still have no audio track (e.g., a screen recording with no microphone). These are different problems with different solutions.

---

## 🎵 Milestone 3: The Transcription Pipeline

> **Goal:** Build the core audio extraction and speech-to-text engine.
>
> **What you'll achieve:** Working audio extraction via FFmpeg and a Whisper-powered transcription engine with GPU support, fallback handling, and structured output.

---

### 🎫 PROJ-007 — Build the Audio Extractor

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1–1.5 hours |
| **Dependencies** | PROJ-003 |

**Goal (What you will build/learn):**
Create a module that extracts the audio track from a video file and saves it as a 16 kHz mono WAV file — the exact format Whisper expects.

**Background (Why this matters):**
Whisper can't read video files directly — it only accepts audio. We need to strip out the audio track and convert it to a specific format: 16-bit PCM, 16,000 Hz sample rate, mono channel. FFmpeg is the industry-standard tool for this. You'll learn how to call FFmpeg from Python, build command-line arguments programmatically, and perform sanity checks on the output.

**Tasks:**

1. Create `video_transcriber/audio_extractor.py`.
2. Import `AUDIO_SAMPLE_RATE` and `AUDIO_CHANNELS` from your config module.
3. Create an `extract_audio(video_path, output_dir)` function that:
   - Creates the output directory if it doesn't exist (`mkdir(parents=True, exist_ok=True)`)
   - Constructs an FFmpeg command with these flags:
     - `-y` (overwrite without asking)
     - `-i <input>` (input file)
     - `-vn` (skip the video stream — audio only)
     - `-acodec pcm_s16le` (16-bit PCM encoding)
     - `-ar 16000` (sample rate from config)
     - `-ac 1` (channels from config)
   - Runs the command using `subprocess.run()` with `capture_output=True`
   - Checks the return code — raise `RuntimeError` if FFmpeg failed
   - Performs a sanity check: if the output `.wav` file is ≤ 44 bytes (just a WAV header), delete it and raise `RuntimeError`
   - Logs the output file size and returns the path to the `.wav` file

**Acceptance Criteria:**

- [ ] Valid video → produces a `.wav` file in the output directory
- [ ] Output WAV filename matches the video stem (e.g., `lesson01.mp4` → `lesson01.wav`)
- [ ] Invalid video → raises `RuntimeError` with FFmpeg error details
- [ ] Empty/silent audio → raises `RuntimeError` about empty file
- [ ] Output directory is created automatically if it doesn't exist

**Hints:**
- `Path.stem` gives you the filename without extension.
- A WAV file header alone is 44 bytes — if the file is that small, the audio track was empty.
- Remember to convert `Path` objects to strings when passing to subprocess: `str(video_path)`.

**⚠️ Common Mistakes:**
- Forgetting `-y` flag — FFmpeg will hang waiting for user confirmation to overwrite
- Not checking the return code — FFmpeg returns 0 on success, non-zero on failure
- Forgetting to pass `text=True` to `subprocess.run()` — stderr will be bytes, not a string

---

### 🎫 PROJ-008 — Build the Transcriber Engine (Core)

| Field | Details |
|---|---|
| **Difficulty** | 🔴 Advanced |
| **Est. Time** | 2–3 hours |
| **Dependencies** | PROJ-007 |

**Goal (What you will build/learn):**
Build the heart of the application — a `TranscriberEngine` class that loads a Whisper model onto the GPU (or CPU) and transcribes audio files to text with timing information.

**Background (Why this matters):**
This is where the AI magic happens. OpenAI's Whisper is a neural network trained on 680,000 hours of multilingual audio. You'll learn how to load an AI model, manage GPU memory, handle precision (FP16 vs FP32), and structure the output. The engine is a class (not a function) because we need to load the model _once_ and reuse it across multiple transcriptions — loading takes several seconds.

**Tasks:**

1. Create `video_transcriber/transcriber.py`.
2. Create a `TranscriberEngine` class with:
   - **`__init__(self, model_name, device, language)`**:
     - Auto-detect device if not provided (using your `detect_device()` function)
     - Determine whether to use FP16 (half-precision) — only on CUDA GPUs with compute capability ≥ 7.0
     - Load the Whisper model using `whisper.load_model(model_name, device=device)`
     - Handle `torch.cuda.OutOfMemoryError` by falling back to CPU
     - Log the model loading time
   - **`transcribe(self, audio_path)`**:
     - Run `self.model.transcribe()` with the appropriate options
     - Handle CUDA Out-of-Memory during transcription by retrying on CPU
     - Handle FP16 failures (NaN errors) by retrying with FP32
     - Extract and structure segments with `start`, `end`, and `text` for each
     - Calculate duration from the last segment's end time
     - Return a dict with keys: `text`, `segments`, `language`, `duration`, `elapsed`, `device`
     - Log performance stats (elapsed time, speed relative to realtime)
   - **`release(self)`**:
     - Delete the model
     - Call `torch.cuda.empty_cache()` to free GPU memory
     - Log that cleanup is complete

**Acceptance Criteria:**

- [ ] `TranscriberEngine("base")` loads a model without error
- [ ] `engine.transcribe(wav_file)` returns a dict with all required keys
- [ ] `result["segments"]` is a list of dicts with `start`, `end`, `text` keys
- [ ] If CUDA runs out of memory, the engine automatically falls back to CPU
- [ ] `engine.release()` frees GPU memory
- [ ] Performance stats are logged after each transcription

**Hints:**
- `torch.cuda.get_device_capability(0)` returns a tuple like `(7, 5)` for compute capability 7.5.
- Whisper's `transcribe()` returns a dict with `"text"`, `"segments"`, and `"language"` keys.
- Use `time.time()` before and after transcription to measure elapsed time.
- "FP16" means 16-bit floating point — faster but less precise. Some older GPUs produce NaN (Not a Number) errors with FP16.

**⚠️ Common Mistakes:**
- Not wrapping the model load in a try/except for `OutOfMemoryError` — large models on small GPUs will crash
- Forgetting to strip whitespace from segment text (Whisper sometimes adds leading spaces)
- Computing duration from the raw result instead of from the last segment's end time

**📝 Alternative Approach:**
Instead of a class, you could use standalone functions with a module-level global model. The class approach is better because it encapsulates the model lifecycle (load → use → release) and makes it easy to swap models or run multiple engines.

---

### 🎫 PROJ-009 — Build the Output Formatter

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1–1.5 hours |
| **Dependencies** | PROJ-008 |

**Goal (What you will build/learn):**
Create a module that saves transcription results in three formats: plain text (`.txt`), subtitle (`.srt`), and structured data (`.json`). Include a dispatcher function that routes to the right formatter.

**Background (Why this matters):**
Different users need different formats. A student reviewing lectures wants plain text. A video editor needs `.srt` subtitles with timestamps. A developer integrating with other tools wants structured `.json`. You'll learn the SRT subtitle format (an industry standard), JSON serialization, and the **dispatcher pattern** — a clean alternative to long if/elif chains.

**Tasks:**

1. Create `video_transcriber/output_formatter.py`.
2. Build a helper function `_fmt_timestamp(seconds)` that converts a float (e.g., `3723.456`) to SRT format: `HH:MM:SS,mmm` (e.g., `01:02:03,456`).
3. Implement three save functions:
   - **`save_txt(result, output_path)`** — writes `result["text"]` to a `.txt` file
   - **`save_srt(result, output_path)`** — writes SRT-formatted subtitles with timestamps from `result["segments"]`
   - **`save_json(result, output_path)`** — writes the entire result dict as pretty-printed JSON
4. Implement `save_all(result, output_path)` that calls all three and returns a list of created paths.
5. Create a `FORMATTERS` dictionary mapping format strings to functions:
   ```
   {"txt": save_txt, "srt": save_srt, "json": save_json, "all": save_all}
   ```
6. Create a `save(result, output_path, fmt)` dispatcher function that looks up `fmt` in `FORMATTERS` and calls the matching function.

**Acceptance Criteria:**

- [ ] `save_txt()` creates a `.txt` file with the transcript text
- [ ] `save_srt()` creates a valid `.srt` file with numbered segments, timestamps, and text
- [ ] `save_json()` creates a pretty-printed `.json` file
- [ ] `save_all()` creates all three files and returns their paths
- [ ] `save(result, path, "srt")` correctly dispatches to `save_srt`
- [ ] Unknown format raises `ValueError`
- [ ] All functions auto-create parent directories

**Hints:**
- SRT format for each segment: line 1 = index number, line 2 = `start --> end` timestamps, line 3 = text, line 4 = blank line.
- Use `json.dumps(result, indent=2, ensure_ascii=False)` for pretty JSON that supports Unicode.
- Use `output_path.with_suffix(".txt")` to change the file extension cleanly.
- Each save function should call `output_path.parent.mkdir(parents=True, exist_ok=True)`.

**⚠️ Common Mistakes:**
- SRT timestamps use a comma for milliseconds (`01:02:03,456`), NOT a period. This is a real gotcha that breaks many subtitle players.
- Forgetting the blank line between SRT segments — this breaks the format.
- Not using `ensure_ascii=False` in JSON output — non-English characters will be escaped as `\uXXXX`.

---

### 🧠 Milestone 3 Checkpoint

**Reflection Prompts:**
1. Why do we load the Whisper model once and reuse it, instead of loading it fresh for each file?
2. What's the difference between FP16 and FP32, and when would FP16 fail?
3. Why does the SRT format use commas for milliseconds instead of periods?
4. What's the "dispatcher pattern" and why is it better than a chain of `if/elif`?

**Quiz:**
- Q: If a 60-second video transcribes in 10 seconds, what's the speed factor?
  - A: 6.0× realtime.
- Q: Why do we extract audio to WAV instead of MP3?
  - A: WAV is uncompressed (PCM), so there's no quality loss. Whisper expects raw 16-bit PCM audio at 16 kHz. MP3 would introduce compression artifacts and require an extra decoding step.
- Q: What happens if you try to load the `large` Whisper model on a GPU with only 2 GB VRAM?
  - A: The engine catches `torch.cuda.OutOfMemoryError` and automatically falls back to loading the model on CPU instead.

---

## 🚀 Milestone 4: The CLI Interface

> **Goal:** Wire everything together into a command-line tool that real users can run.
>
> **What you'll achieve:** A fully functional CLI with argument parsing, a startup banner, and support for both single-file and batch modes.

---

### 🎫 PROJ-010 — Build the Argument Parser

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 45–60 min |
| **Dependencies** | PROJ-006, PROJ-009 |

**Goal (What you will build/learn):**
Create a robust command-line argument parser using Python's `argparse` module with input path, output directory, model selection, format choice, language override, and verbosity flags.

**Background (Why this matters):**
The CLI is how power users, developers, and automation scripts interact with the tool. A well-designed argument parser provides help text (`--help`), validates choices, sets sensible defaults, and makes the tool self-documenting. `argparse` is Python's built-in solution — no extra dependencies needed.

**Tasks:**

1. Create `main.py` at the project root.
2. Use `argparse.ArgumentParser` to define these arguments:
   - `-i / --input` (required) — Path to a video file or folder
   - `-o / --output` (default: `"output"`) — Output directory
   - `-m / --model` (default: `"base"`, choices from `WHISPER_MODELS`) — Whisper model size
   - `-f / --format` (default: `"all"`, choices: `txt`, `srt`, `json`, `all`) — Output format
   - `-l / --language` (default: `None`) — Force language (ISO code)
   - `--no-log` (flag) — Skip writing a CSV summary log
   - `-v / --verbose` (flag) — Enable debug-level logging
3. Add helpful descriptions for each argument.
4. Create a `_setup_logging(verbose)` function that configures Python logging format and level.
5. Create a `_print_banner(device_info)` function that prints an attractive startup banner showing device information.

**Acceptance Criteria:**

- [ ] `python main.py --help` shows all arguments with descriptions
- [ ] `python main.py -i test.mp4` uses correct defaults for all other arguments
- [ ] Invalid model choice produces a clear error (handled by argparse)
- [ ] `-v` flag sets logging to DEBUG level
- [ ] Banner prints GPU details (or CPU fallback message)

**Hints:**
- Use `choices=WHISPER_MODELS` in `add_argument` to restrict valid values.
- `action="store_true"` creates a boolean flag (e.g., `--verbose`).
- The banner is purely cosmetic but makes the tool feel polished and professional.

---

### 🎫 PROJ-011 — Implement the Main Pipeline

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1–1.5 hours |
| **Dependencies** | PROJ-010 |

**Goal (What you will build/learn):**
Write the `main()` function that orchestrates the full pipeline: parse args → detect device → discover files → load model → process files → print summary → cleanup.

**Background (Why this matters):**
This is where all your modules come together. The `main()` function is the conductor of an orchestra — it doesn't play an instrument itself, but coordinates all the different modules. You'll also learn about clean exit codes (returning 0 for success, 1 for failure) and the `if __name__ == "__main__"` pattern.

**Tasks:**

1. In `main.py`, create a `main(argv=None)` function that:
   - Parses command-line arguments
   - Sets up logging based on verbosity
   - Gets device info and prints the banner
   - Discovers files using `discover_files()` (catch errors and return exit code 1)
   - Determines if running in batch or single mode
   - Creates a `TranscriberEngine` with the selected model and device
   - Creates a `BatchProcessor` (you'll build this in the next milestone — for now, note the dependency)
   - Runs the batch processor and prints the summary
   - Returns 0 for success, 1 if all files failed
2. Add the standard entry point guard:
   ```python
   if __name__ == "__main__":
       sys.exit(main())
   ```

**Acceptance Criteria:**

- [ ] `python main.py -i video.mp4` transcribes the video and saves output files
- [ ] `python main.py -i ./videos/` processes all videos in the folder
- [ ] Invalid input path gives a clear error message
- [ ] Program exits with code 0 on success, 1 on failure
- [ ] The model is released (GPU memory freed) before exit

**Hints:**
- `sys.exit(main())` passes the return value of `main()` as the process exit code.
- `argv=None` means `argparse` reads from `sys.argv` by default, but you can pass a custom list for testing.
- Call `engine.release()` in a `finally` block or at the end to ensure cleanup happens even on errors.

**⚠️ Common Mistakes:**
- Forgetting to release the engine — this leaks GPU memory
- Not returning an exit code — the shell can't tell if the program succeeded or failed
- Putting the `if __name__` block inside the function instead of at module level

---

### 🧠 Milestone 4 Checkpoint

**Reflection Prompts:**
1. Why does `main()` accept an optional `argv` parameter instead of always reading `sys.argv`?
2. What's the purpose of `sys.exit(main())` and what happens if you just call `main()` directly?
3. Why do we use `return 1` for errors instead of `sys.exit(1)` inside `main()`?

---

## 🔄 Milestone 5: Batch Processing & Fault Tolerance

> **Goal:** Build a production-grade batch processor that handles failures gracefully and generates detailed reports.
>
> **What you'll achieve:** A `BatchProcessor` class with per-file error isolation, progress reporting, and CSV summary export.

---

### 🎫 PROJ-012 — Design the Result Data Classes

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 45–60 min |
| **Dependencies** | PROJ-009 |

**Goal (What you will build/learn):**
Use Python's `dataclasses` to create structured containers for per-file results (`FileResult`) and aggregate batch summaries (`BatchSummary`).

**Background (Why this matters):**
When processing 100 videos, you need to track what happened to each one: did it succeed? How long did it take? What went wrong? Plain dictionaries would work but are error-prone (typos in key names, no IDE autocomplete). `@dataclass` gives you a typed, self-documenting data structure that behaves like a class but requires minimal boilerplate. This is a modern Python pattern every developer should know.

**Tasks:**

1. Create `video_transcriber/batch_processor.py`.
2. Create a `FileResult` dataclass with fields:
   - `filename: str`
   - `status: str` (default `"pending"`) — will be set to `"success"`, `"failed"`, or `"skipped"`
   - `error: Optional[str]` (default `None`)
   - `language: Optional[str]` (default `None`)
   - `audio_duration: float` (default `0.0`)
   - `transcribe_time: float` (default `0.0`)
   - `speed_factor: float` (default `0.0`)
   - `output_files: List[str]` (default empty list — use `field(default_factory=list)`)
3. Create a `BatchSummary` dataclass with fields:
   - `total_files: int` (default `0`)
   - `succeeded: int`, `failed: int`, `skipped: int` (all default `0`)
   - `total_audio_duration: float`, `total_elapsed: float` (default `0.0`)
   - `results: List[FileResult]` (default empty list)
   - `device: str`, `model: str`, `started_at: str` (all default `""`)

**Acceptance Criteria:**

- [ ] `FileResult("test.mp4")` creates an instance with all defaults
- [ ] `result.status` starts as `"pending"` and can be updated
- [ ] `BatchSummary(total_files=5)` works correctly
- [ ] IDE autocomplete works for all fields (benefit of dataclasses vs dicts)

**Hints:**
- You must use `field(default_factory=list)` for mutable defaults. Writing `output_files: List[str] = []` will share the SAME list between all instances — a classic Python gotcha.
- Import `dataclass` and `field` from the `dataclasses` module.

**⚠️ Common Mistakes:**
- Using `= []` as a default for a list field — this is the biggest `@dataclass` gotcha. All instances will share the same list object.
- Forgetting `Optional` from `typing` — `error: str = None` works at runtime but is technically incorrect typing.

---

### 🎫 PROJ-013 — Implement the Batch Processor

| Field | Details |
|---|---|
| **Difficulty** | 🔴 Advanced |
| **Est. Time** | 2–3 hours |
| **Dependencies** | PROJ-012, PROJ-007, PROJ-008, PROJ-009 |

**Goal (What you will build/learn):**
Build a `BatchProcessor` class that processes a list of video files sequentially with fault tolerance — each file is extracted, transcribed, and formatted independently, so a failure in one file doesn't stop the rest.

**Background (Why this matters):**
In the real world, you never have perfect input. Some files might be corrupted, have no audio, or cause GPU memory issues. A production-quality tool must handle these cases gracefully. The batch processor wraps the entire pipeline (extract → transcribe → format) per file in a try/except block, categorizing failures and continuing to the next file. This "fault isolation" pattern is used everywhere from web servers to data pipelines.

**Tasks:**

1. In `batch_processor.py`, create a `BatchProcessor` class with:
   - `__init__(self, engine, output_dir, output_format)`: store references to the transcriber engine, output directory, and format
   - `process(self, files)`: iterate over files, calling `_process_single()` for each, collecting results into a `BatchSummary`, and printing progress
   - `_process_single(self, video_path)`: process one file through the full pipeline:
     1. Extract audio (to a `_audio` subdirectory within the output dir)
     2. Transcribe the extracted audio
     3. Save the output in the requested format
     4. Create a `FileResult` with all the stats
     5. Catch specific errors:
        - `UnsupportedFormatError`, `NoAudioStreamError` → status `"skipped"`, log warning
        - Any other exception → status `"failed"`, log error
2. In the `process()` method, print progress for each file:
   - Show `[current/total] filename` header
   - Show ✅ with timing for success, ❌ for failure, ⏭ for skipped
3. Calculate `total_elapsed` for the entire batch run.

**Acceptance Criteria:**

- [ ] 3 valid files → all processed, `summary.succeeded == 3`
- [ ] 1 valid + 1 corrupted → 1 succeeds, 1 fails, processing continues
- [ ] Each `FileResult` has correct `status`, `transcribe_time`, `speed_factor`
- [ ] Progress is printed to stdout for each file
- [ ] `summary.total_elapsed` reflects the actual wall-clock time

**Hints:**
- Calculate `speed_factor` as `audio_duration / transcribe_time` (guard against division by zero).
- The `save()` dispatcher you built in PROJ-009 returns either a single `Path` or a list of `Path`s depending on the format — handle both cases.
- `datetime.now().strftime("%Y-%m-%d %H:%M:%S")` gives a clean timestamp for `started_at`.

---

### 🎫 PROJ-014 — Build the Summary Printer & CSV Export

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1–1.5 hours |
| **Dependencies** | PROJ-013 |

**Goal (What you will build/learn):**
Create a beautiful console summary table and a CSV export function for batch processing results.

**Background (Why this matters):**
After processing dozens of files, the user needs a quick visual summary: how many succeeded, how many failed, total time, and overall speed. The CSV export provides a machine-readable log that can be opened in Excel or processed by other tools. You'll learn formatted string output and Python's `csv` module.

**Tasks:**

1. Create a `print_summary(summary)` function that prints:
   - Decorated header with `═` characters
   - Start time, model name, device
   - Total files, succeeded count (✅), failed count (❌), skipped count (⏭)
   - Total audio duration (seconds and minutes)
   - Total wall-clock time
   - Overall speed factor (audio duration / elapsed time)
   - A per-file detail table with columns: File, Status, Time, Audio, Speed
2. Create a `save_summary_csv(summary, output_dir)` function that:
   - Writes a CSV file (`batch_summary.csv`) with one row per file
   - Columns: File, Status, Error, Language, Audio Duration, Transcribe Time, Speed Factor, Output Files
   - Appends an aggregate TOTAL row at the bottom
   - Returns the path to the CSV file

**Acceptance Criteria:**

- [ ] Summary table prints cleanly to the terminal with aligned columns
- [ ] CSV file opens correctly in Excel/LibreOffice
- [ ] File names longer than 30 characters are truncated in the console table
- [ ] Missing values show `"—"` in the console instead of `0.0`
- [ ] CSV includes all files and a TOTAL row

**Hints:**
- Use f-string alignment: `f"{name:<30}"` for left-aligned, `f"{value:>7}"` for right-aligned.
- Use Python's `csv.writer` — it handles quoting and escaping automatically.
- Truncate long filenames: `name[:28] + ".."` if length exceeds 30.

---

### 🧠 Milestone 5 Checkpoint

**Reflection Prompts:**
1. Why do we isolate each file's processing in a try/except instead of wrapping the entire loop?
2. What's the purpose of the three statuses: `"success"`, `"failed"`, and `"skipped"`? Why not just two?
3. Why use `@dataclass` instead of plain dictionaries for `FileResult` and `BatchSummary`?
4. When would you use the `--no-log` flag to skip CSV generation?

**Quiz:**
- Q: If a batch of 10 files has 7 successful and 3 failed, what exit code should `main()` return?
  - A: `0` (success) — because at least some files succeeded. Only return `1` if ALL files failed.
- Q: Why do we use `field(default_factory=list)` instead of `= []` in dataclasses?
  - A: Mutable default arguments are shared across all instances. `default_factory` creates a _new_ list for each instance.

---

## 🌐 Milestone 6: The Web Interface

> **Goal:** Build an interactive, browser-based UI using Gradio.
>
> **What you'll achieve:** A polished web application where users can upload videos, select options, and download transcripts — no command-line knowledge required.

---

### 🎫 PROJ-015 — Build the Gradio Web Interface

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1.5–2 hours |
| **Dependencies** | PROJ-009, PROJ-008 |

**Goal (What you will build/learn):**
Create a Gradio-powered web UI that lets users upload a video, select a model size, choose a language and output format, and download the transcript — all from the browser.

**Background (Why this matters):**
Not everyone is comfortable with the command line. A web UI makes your tool accessible to non-technical users. Gradio is a Python library specifically designed for ML demos — you can build a full-featured web interface in under 100 lines of code. It handles file uploads, downloads, progress bars, and even theming out of the box.

**Tasks:**

1. Create `app.py` at the project root.
2. Implement engine caching:
   - Create a module-level cache dict that stores the current `TranscriberEngine`
   - Only reload the engine when the selected model changes
   - Release the old engine before loading a new one
3. Create a `_device_label()` helper that returns a human-readable device string (e.g., "⚡ GPU: RTX 3080 (10 GB VRAM, CUDA 12.1)").
4. Create a `transcribe_video()` function (the callback) that:
   - Validates the upload (raise `gr.Error` if no file)
   - Extracts audio to a temporary directory
   - Transcribes using the cached engine
   - Saves output files in the requested format
   - Builds a stats string (language, duration, time, speed, device)
   - Returns: transcript text, stats markdown, list of downloadable file paths
5. Build the UI using `gr.Blocks`:
   - Apply a theme: `gr.themes.Soft(primary_hue="indigo", secondary_hue="slate")`
   - Left column: video upload, model dropdown, language dropdown, format dropdown, transcribe button
   - Right column: transcript textbox (read-only, with copy button), stats markdown, file download
   - Wire the button click to the `transcribe_video` function
6. Add a `gr.Progress(track_tqdm=True)` parameter to show progress updates.
7. Launch with `ui.launch(server_name="0.0.0.0", server_port=7860)`.

**Acceptance Criteria:**

- [ ] `python app.py` starts a server at `http://localhost:7860`
- [ ] Video upload works (drag-and-drop or file picker)
- [ ] Clicking "Transcribe" produces transcript text, stats, and downloadable files
- [ ] Changing the model reloads the engine (you can check via logs)
- [ ] Progress bar shows during transcription
- [ ] Theme looks polished (not the default Gradio gray)

**Hints:**
- Use `tempfile.TemporaryDirectory()` as a context manager for scratch audio files.
- `gr.Progress` must be the last parameter in your function signature.
- `gr.Video(label="Upload Video")` handles video upload and preview.
- Use `gr.Row()` and `gr.Column(scale=N)` for layout — `scale` controls relative width.

**⚠️ Common Mistakes:**
- Not caching the engine — each transcription would re-download and reload the model (20+ seconds wasted)
- Forgetting to handle the "no file uploaded" case — Gradio passes `None` if nothing is uploaded
- Not using `tempfile` — temporary files would pile up and fill the disk

---

### 🧠 Milestone 6 Checkpoint

**Reflection Prompts:**
1. Why do we cache the `TranscriberEngine` instead of creating a new one for each request?
2. What's the benefit of `tempfile.TemporaryDirectory()` over creating a manual temp folder?
3. Why do we launch with `server_name="0.0.0.0"` instead of `"localhost"`?
4. How does `gr.Progress(track_tqdm=True)` work without us writing progress bar logic?

---

## ✨ Milestone 7: Polish & Quality of Life

> **Goal:** Add the finishing touches that separate a hobby project from a professional tool.
>
> **What you'll achieve:** Syntax validation tooling, clean project structure, and production-readiness.

---

### 🎫 PROJ-016 — Add a Syntax Checker Script

| Field | Details |
|---|---|
| **Difficulty** | 🟢 Beginner |
| **Est. Time** | 30 min |
| **Dependencies** | PROJ-011, PROJ-015 |

**Goal (What you will build/learn):**
Create a quick utility script that parses every `.py` file in the project to catch syntax errors early — a simple form of static analysis.

**Background (Why this matters):**
In larger projects, a syntax error in one file can be hard to track down. This script uses Python's `ast` (Abstract Syntax Tree) module to parse every file without actually running it. It's a lightweight quality check that catches typos, missing colons, unmatched parentheses, and other syntax issues before you even run the code.

**Tasks:**

1. Create `check_syntax.py` at the project root.
2. Use `glob.glob("**/*.py", recursive=True)` to find all Python files.
3. For each file (except itself), use `ast.parse()` to check syntax.
4. Collect any `SyntaxError` exceptions and print them at the end.
5. Exit with code 1 if any errors were found, 0 otherwise.
6. Print a success message showing the count of files checked.

**Acceptance Criteria:**

- [ ] Running `python check_syntax.py` shows "ALL X FILES OK" when there are no syntax errors
- [ ] Introducing a deliberate typo in any `.py` file is caught and reported
- [ ] The script doesn't try to check itself
- [ ] Exit code is 1 on failure, 0 on success

---

### 🎫 PROJ-017 — End-to-End Testing & Documentation

| Field | Details |
|---|---|
| **Difficulty** | 🟡 Intermediate |
| **Est. Time** | 1–2 hours |
| **Dependencies** | PROJ-016 |

**Goal (What you will build/learn):**
Test the complete application end-to-end in both CLI and Web UI modes, verify output correctness, and ensure all error paths work as expected.

**Background (Why this matters):**
Testing the integrated system catches issues that testing individual modules won't find — like import errors between modules, incorrect argument passing, or output format mismatches. This is your final quality gate before calling the project "done."

**Tasks:**

1. **CLI Single File Test:**
   - Run: `python main.py -i <any_video.mp4> -m tiny -f all`
   - Verify: `.txt`, `.srt`, and `.json` files are created in `output/`
   - Check: `.srt` file has valid timestamp format, `.json` is valid JSON
2. **CLI Batch Test:**
   - Create a folder with 2–3 short video files
   - Run: `python main.py -i ./test_videos/ -m tiny`
   - Verify: all files are processed, summary table prints, CSV log is generated
3. **Error Handling Test:**
   - Try a non-existent file → should get a clear error
   - Try a non-video file (e.g., `.txt`) → should get `UnsupportedFormatError`
   - Try `--model invalid` → argparse should reject it
4. **Web UI Test:**
   - Run `python app.py` and open `http://localhost:7860`
   - Upload a video, select options, click Transcribe
   - Verify transcript appears, stats show, files are downloadable
5. Run `python check_syntax.py` to validate all files parse correctly.

**Acceptance Criteria:**

- [ ] CLI single-file transcription produces correct output in all 3 formats
- [ ] CLI batch mode processes all files and generates summary CSV
- [ ] All expected error messages appear for invalid inputs
- [ ] Web UI completes a full transcription cycle
- [ ] `check_syntax.py` reports all files OK
- [ ] GPU acceleration is used when available (check stats output)

---

### 🧠 Milestone 7 Checkpoint

**Reflection Prompts:**
1. What kinds of bugs does end-to-end testing catch that unit testing might miss?
2. Why is it important to test error paths, not just the "happy path"?
3. How could you automate these tests in the future? (Think: `pytest`, CI/CD)

---

## 🎓 What You've Learned

Congratulations! By completing this project, you've built a **production-grade AI-powered tool** and learned:

### Python Skills
- ✅ Virtual environments and dependency management
- ✅ Package structure with `__init__.py`
- ✅ Centralized configuration modules
- ✅ Custom exception classes
- ✅ `subprocess` — calling external tools from Python
- ✅ `pathlib` — modern file path handling
- ✅ `argparse` — professional CLI argument parsing
- ✅ `dataclasses` — typed, structured data containers
- ✅ `logging` — proper logging vs. `print()`
- ✅ `csv` and `json` — data serialization
- ✅ `tempfile` — safe temporary file management
- ✅ `ast` — Python's Abstract Syntax Tree for static analysis

### Software Engineering Patterns
- ✅ **Dispatcher pattern** — function routing via dictionaries
- ✅ **Engine caching** — avoiding expensive reloads
- ✅ **Fault isolation** — per-item error handling in batch operations
- ✅ **Graceful degradation** — GPU → CPU fallback
- ✅ **Separation of concerns** — each module has one responsibility
- ✅ **Data flow architecture** — pipeline-style processing

### AI/ML Concepts
- ✅ Loading and running pre-trained AI models
- ✅ GPU vs CPU inference
- ✅ FP16 vs FP32 precision trade-offs
- ✅ CUDA compute capabilities
- ✅ Memory management for GPU workloads

### Tools & Technologies
- ✅ **OpenAI Whisper** — speech recognition
- ✅ **PyTorch** — deep learning framework
- ✅ **FFmpeg** — audio/video processing
- ✅ **Gradio** — rapid web UI for ML models
- ✅ **SRT subtitle format** — industry-standard subtitle format

---

## 🚀 Suggestions for Extensions

Ready for more? Here are ideas to take the project further:

| Extension | Difficulty | Description |
|---|---|---|
| 🧪 **Unit Tests** | Intermediate | Add `pytest` tests for each module with mock video files |
| 🔄 **Parallel Batch Processing** | Advanced | Use `concurrent.futures` to transcribe multiple files simultaneously |
| 📊 **Speaker Diarization** | Advanced | Detect and label different speakers using `pyannote.audio` |
| 🌐 **REST API** | Intermediate | Wrap the engine in a FastAPI server for programmatic access |
| 🐳 **Docker Support** | Intermediate | Containerize the app for one-command deployment |
| 📱 **Real-Time Transcription** | Advanced | Stream audio from a microphone for live subtitles |
| 🔍 **Keyword Search** | Beginner | Search across transcribed files for specific words or phrases |
| 📈 **Confidence Scores** | Intermediate | Display per-word confidence from Whisper's logits |
| 🌍 **Translation** | Intermediate | Add translation using Whisper's built-in translation task |
| 🎨 **Custom Themes** | Beginner | Add more Gradio theme options or a dark mode toggle |

---

> _"The best way to learn is to build. The best way to build is to understand. This roadmap gives you both."_
>
> Happy coding! 🎬✨
