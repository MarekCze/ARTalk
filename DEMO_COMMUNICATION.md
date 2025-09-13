# ARTalk Demo: Frontend ↔ Model Communication

This document explains how the ARTalk demo (launched via `python inference.py --run_app`) sends audio from the frontend to the model and returns results.

## Overview
- The demo UI is implemented with Gradio Blocks inside the same Python process as the model (`run_gradio_app` in `ARTalk/inference.py`).
- The browser uploads/records audio and sends it to the Gradio server over HTTP (handled by Gradio). No custom WebSocket/WebRTC is used.
- The server loads the audio, performs inference to generate motion, renders a video, and returns file paths to the client.

## Data Flow Summary
1. User uploads/records audio or enters text in the Gradio UI.
2. Gradio sends the audio file to the server; `process_audio(...)` receives a local filepath.
3. Server loads/resamples audio, optionally sets style, and runs model inference (audio → motion).
4. Server renders frames, muxes audio, and writes an MP4.
5. Gradio returns the generated video path and a `.pt` file with motions; the client plays/downloads them.

## Frontend (Gradio)
- Inputs
  - `gr.Audio(type="filepath")` for microphone/uploaded audio.
  - `gr.Textbox` for text input; text is TTS-converted to WAV via `gTTS` on the server.
  - `gr.Dropdown` controls for appearance (`mesh` or GAGAvatar IDs) and style.
- Action
  - Clicking “Generate” triggers `process_audio(...)` on the server.
- How audio is sent
  - Gradio uploads the audio to the server over HTTP, not WebSocket/WebRTC. The server receives a local file path.
- Response
  - Gradio receives server-side file paths for the generated `.mp4` and `.pt` and serves them to the browser. Video autoplays via `gr.Video`.

## Server-Side Handling
- Location: `ARTalk/inference.py`
- Loading audio
  - `torchaudio.load(audio_input)` then resample to 16 kHz and mix to mono: `Resample(sr, 16000)(audio).mean(dim=0)`.
- Style conditioning
  - If a style is chosen: `engine.set_style_motion(style_id)`; otherwise default style is used.
- Model inference (audio → motion)
  - `pred_motions = engine.inference(audio)` which calls `BitwiseARModel.inference(...)` (in `ARTalk/app/models.py`).
  - Audio is encoded by Wav2Vec2 or MiMi, then an autoregressive transformer predicts motion codes at ~25 FPS.
- Rendering (motion → video)
  - `engine.rendering(audio, pred_motions, ...)` converts the predicted motions to frames using FLAME mesh (or GAGAvatar if available) and writes an MP4 with the original audio via `write_video(..., fps=25, sr=16000)`.
- Outputs
  - Returns two paths to Gradio: the generated video (`.mp4`) and the motion sequence (`.pt`).

## Networking / IPC
- No custom WebSocket, Socket.IO, or WebRTC code. Any `websockets` dependency is incidental; the demo uses standard Gradio HTTP upload/response.
- The model runs in-process with the server started by `python inference.py --run_app` and serves on `0.0.0.0:8960`.

## Key Files and Functions
- `ARTalk/inference.py`
  - `run_gradio_app(engine)`: defines the Gradio UI and callbacks.
  - `process_audio(...)`: loads audio, runs inference, renders video, returns file paths.
  - `ARTAvatarInferEngine.inference(...)`: wraps model inference.
  - `ARTAvatarInferEngine.rendering(...)`: renders frames and writes video.
- `ARTalk/app/models.py`
  - `BitwiseARModel.inference(...)`: core audio → motion generation.
- `ARTalk/app/flame_model/*`, `ARTalk/app/utils_videos.py`: mesh rendering and video writing.

## Notes
- Processing is batched (upload → process → return files); there is no streaming audio or streaming response in the demo.

