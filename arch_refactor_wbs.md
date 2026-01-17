# ARTalk Streaming Refactor Work Breakdown Structure

Goal: Enable true streaming inference by carrying autoregressive state across audio chunks (400–2000 ms). This plan is sequential; each task depends on previous tasks. No code is included here—this is an implementation plan.

---

## Task 1 — Baseline Architecture Audit
**Scope**
- Read and summarize how audio flows from input to motion output in the current inference path.
- Identify where state is initialized and consumed in `BitwiseARModel.inference` and `ARTAvatarInferEngine.inference`.

**Goals**
- Produce a short architecture note describing:
  - audio preprocessing assumptions (sample rate, mono)
  - internal chunking behavior (patch length, frame rate)
  - stateful components that must carry across chunks
- Verify the exact tensors and shapes for state (e.g., `prev_code_bits`, `prev_attn_feat`).

**Dependencies**
- None.

**Completion Criteria**
- A written summary (in your notes or a short file) that maps the existing inference flow and identifies all state that must persist across streaming calls.

---

## Task 2 — Streaming State Design
**Scope**
- Define a minimal “streaming state” object (data structure) to persist between chunk calls.
- Specify ownership (model-level vs engine-level) and lifecycle (init/reset on utterance boundaries).

**Goals**
- Produce a clear, explicit state spec including:
  - `prev_code_bits`
  - `prev_attn_feat`
  - any required style conditioning (e.g., `motion_style_cond` or `style_motion` reference)
  - audio remainder buffer (unconsumed samples)
  - book-keeping fields (frames emitted, sample count, etc.)
- State shape and device placement rules.

**Dependencies**
- Task 1.

**Completion Criteria**
- A state schema specification with field names, types, shapes, and when they are updated.

---

## Task 3 — Model API Refactor Plan (Stateful Inference)
**Scope**
- Plan the minimal refactor of `BitwiseARModel.inference` into:
  - `init_stream_state(...)`
  - `stream_step(audio_chunk, state)`
- Keep behavior identical for non-streaming mode.

**Goals**
- Provide a step-by-step mapping from the current `inference` implementation to the new APIs.
- Define precise inputs/outputs:
  - `init_stream_state`: accepts audio batch metadata and returns state
  - `stream_step`: consumes exactly one patch-sized audio segment and returns predicted motion + updated state
- Identify any shared logic that should be extracted to avoid duplication.

**Dependencies**
- Task 1, Task 2.

**Completion Criteria**
- A refactor blueprint describing which code blocks move to which function and the new function signatures.

---

## Task 4 — Engine-Level Streaming Wrapper Design
**Scope**
- Plan changes to `ARTAvatarInferEngine` to add streaming control:
  - `start_stream(style_id)`
  - `push_audio(audio_chunk)`
  - `finalize_stream()`
- Define how audio is buffered and when `stream_step` is called.

**Goals**
- Specify how to:
  - resample incoming chunks to 16 kHz mono (if not already)
  - accumulate samples until `patch_audio_length` is reached
  - emit only the newly generated frames per call
  - handle last partial chunk (pad + trim)

**Dependencies**
- Task 2, Task 3.

**Completion Criteria**
- A clear API contract for the streaming wrapper including inputs/outputs and state transitions.

---

## Task 5 — Non-Streaming Path Compatibility Plan
**Scope**
- Ensure existing single-call inference (current behavior) remains intact.
- Identify minimal changes needed to keep CLI and Gradio paths unchanged.

**Goals**
- Define how the old `inference(audio)` flow maps to:
  - create state
  - process full audio as multiple patch steps
  - return motion identical to current output
- Avoid changing current command line arguments or UI.

**Dependencies**
- Task 3, Task 4.

**Completion Criteria**
- A compatibility plan noting any interface wrappers or default paths to preserve current behavior.

---

## Task 6 — Boundary Smoothing Strategy
**Scope**
- Plan how to apply smoothing in streaming mode without reprocessing the entire sequence.

**Goals**
- Define a sliding window smoothing scheme:
  - retain last N frames from previous output
  - smooth only overlap + new segment
  - emit only new smoothed frames
- Decide whether to keep the existing Savitzky–Golay filter or replace with a lighter method.

**Dependencies**
- Task 4.

**Completion Criteria**
- A documented smoothing algorithm with parameters (window sizes, overlap length, frame rate assumptions).

---

## Task 7 — Latency and Patch Size Decision
**Scope**
- Decide whether to keep the default patch size (4 s) or reduce it to improve latency.

**Goals**
- Evaluate tradeoffs:
  - Minimal change: keep patch size, accept up to 4 s latency
  - Lower latency: reduce `V_PATCH_NUMS[-1]` and assess retraining requirements
- Document the decision and required downstream changes.

**Dependencies**
- Task 1.

**Completion Criteria**
- A written decision with explicit patch size and consequences for model quality / retraining.

---

## Task 8 — Streaming Test Plan
**Scope**
- Design tests to verify continuity, correctness, and boundary behavior.

**Goals**
- Define at least:
  - Unit test for state persistence across `stream_step`
  - Integration test for chunked vs full-audio equivalence
  - Boundary test with partial final chunk
- Specify metrics for continuity (e.g., frame-to-frame delta distribution, lip sync continuity, no resets).

**Dependencies**
- Task 4, Task 6.

**Completion Criteria**
- A written test plan with input cases, expected behaviors, and pass criteria.

---

## Task 9 — Incremental Rollout Plan
**Scope**
- Provide a safe deployment strategy that does not break existing users.

**Goals**
- Define flags or mode switches (e.g., `streaming=True` or separate API endpoints).
- Plan for staged validation:
  - internal testing
  - optional CLI flag
  - optional UI toggle

**Dependencies**
- Task 5, Task 8.

**Completion Criteria**
- A rollout checklist and a list of user-facing changes (if any).

---

## Task 10 — Documentation Updates Plan
**Scope**
- Plan the documentation updates needed to explain streaming usage.

**Goals**
- List docs to update (e.g., `README.md`, `QUICKSTART.md`), and the exact new sections:
  - streaming API usage
  - chunk size constraints
  - latency/quality tradeoffs

**Dependencies**
- Task 4, Task 7, Task 9.

**Completion Criteria**
- A doc update outline with section headings and bullets.
