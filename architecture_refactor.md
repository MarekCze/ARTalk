Goal
  Process an utterance as a sequence of audio chunks (400–2000 ms), generating
  motion continuously without resetting autoregressive state between chunks.

  High‑level approach
  Expose and persist the model’s autoregressive state across chunk calls, and
  add a streaming wrapper that:

  1. accumulates enough audio samples for one model “patch” window (4 s) or a
     smaller stride if you decide to overlap,
  2. runs inference incrementally,
  3. returns only the new motion frames produced from the latest chunk.

  Current constraints to work with

  - BitwiseARModel.inference internally splits audio into fixed 4‑second “patch”
    chunks using patch_nums[-1]=100 frames at 25 fps. See app/models.py.
  - The model’s continuity depends on two pieces of state updated each internal
    chunk:
      - prev_code_bits (AR motion code indices)
      - prev_attn_feat (attention features carrying past context)
  - Both are initialized to zeros at the start of each call and are not
    externally visible. See app/models.py.

  ———

  ## Minimal changes plan

  ### 1) Formalize a “streaming state” object

  Define a lightweight state container that can be carried between calls:

  - Required fields (from BitwiseARModel.inference):
      - prev_code_bits
      - prev_attn_feat
  - Optional (if you want reproducibility / boundary handling):
      - motion_style_cond (or keep it on the engine instance)
      - prev_audio_remainder (audio samples that weren’t enough to form a full
        patch)
      - total_frames_emitted (for book‑keeping)

  Where it lives:

  - Expose it at the model level (BitwiseARModel) or at the engine level
    (ARTAvatarInferEngine).

  ### 2) Split model inference into “init state” + “step”

  Refactor (conceptually) BitwiseARModel.inference into:

  - init_stream_state(batch)
      - computes motion_style_cond (style encoder)
      - initializes prev_code_bits and prev_attn_feat
  - stream_step(audio_chunk, state)
      - expects audio whose length is exactly patch_audio_length (4 s) or a
        multiple if you decide to allow batching
      - runs the existing inner loop logic for a single audio chunk
      - returns pred_motion_chunk and updated state

  This is the most important change: it separates “state setup” from “state
  updates.”

  ### 3) Add a streaming wrapper at engine level

  Extend ARTAvatarInferEngine with:

  - start_stream(style_id)
      - sets style_motion and creates an initial state via model
        init_stream_state
  - push_audio(chunk)
      - resamples to 16 kHz mono if needed
      - appends to prev_audio_remainder
      - while remainder ≥ patch_audio_length, pop one patch and call stream_step
      - returns only the new predicted motion frames
  - finalize_stream()
      - if remainder exists, pad it to full patch length (zeros)
      - run one more stream_step, then trim output frames to match actual audio
        length
      - reset state if you want to end the utterance

  This wrapper makes the chunk API clean for callers.

  ### 4) Decide on frame granularity vs. latency

  With the current patch size, 4 s is the minimum window for a full model step.
  That’s too large for 400–2000 ms chunks. You have two options:

  A) Minimal change (lowest risk):

  - Accumulate chunks until you have 4 s, then run a step.
  - Latency = up to 4 s.
  - No model changes beyond state exposure.

  B) Low‑risk change to patch size:

  - Reduce V_PATCH_NUMS[-1] in assets/config.json (e.g. from 100 to 25 or 50)
    and retrain or at least test if inference still works.
  - Smaller patch size gives smaller patch_audio_length, lower latency.
  - This likely requires retraining to preserve quality, so it’s not truly
    minimal in training cost.

  If you need real 400–2000 ms online updates without retraining, option A is
  the only safe minimal path.

  ### 5) Boundary smoothing strategy (optional but recommended)

  Even with state carryover, you may want to reduce boundary artifacts at the
  motion level:

  - Apply smoothing only on a sliding window that includes the new chunk and a
    small overlap (e.g., last 0.5–1 s of previous motion).
  - Do not re‑smooth the entire sequence each time (current Savitzky–Golay in
    inference.py assumes full sequence).

  ### 6) Define a stable chunk API contract

  Example contract:

  - input chunk: 16 kHz mono float tensor, 0.4–2.0 s
  - output: predicted motion frames for new audio only
  - state persisted across calls and reset between utterances

  This gives you a clean streaming interface for downstream integration
  (websocket, gRPC, etc.).

  ———

  ## Expected behavior changes

  - Continuity: motion stays stable across chunk boundaries because
    prev_code_bits and prev_attn_feat continue across calls.
  - Latency: tied to patch size; with default 4 s patches, chunking is
    effectively batching.
  - Memory: minimal overhead (state is small).

  ———

  ## Where changes would occur (no code)

  - app/models.py: expose/return state from inference, add step‑level entry
    point
  - inference.py: add streaming engine interface and chunk buffer logic
  - assets/config.json: only if you choose to reduce patch size (would need
    model retraining)

  ———
