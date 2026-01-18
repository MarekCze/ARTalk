#!/usr/bin/env python
# Simple streaming test harness for ARTalk.

import argparse
import os
import re
import torch
import torchaudio

from inference import ARTAvatarInferEngine


def _load_audio(path):
    audio, sr = torchaudio.load(path)
    return audio, sr


def _list_chunks(chunks_dir, utterance_id=None):
    entries = []
    for name in os.listdir(chunks_dir):
        if not name.endswith(".wav"):
            continue
        match = re.match(r"(.+)_([0-9]+)\.wav$", name)
        if not match:
            continue
        uid, idx = match.group(1), int(match.group(2))
        if utterance_id is not None and uid != utterance_id:
            continue
        entries.append((idx, uid, os.path.join(chunks_dir, name)))
    entries.sort(key=lambda x: x[0])
    return entries


def run_streaming(engine, chunks_dir, utterance_id, style_id):
    chunks = _list_chunks(chunks_dir, utterance_id=utterance_id)
    if not chunks:
        raise ValueError("No chunk files found.")
    if utterance_id is None:
        utterance_id = chunks[0][1]

    engine.start_stream(style_id=style_id)
    outputs = []
    for idx, uid, path in chunks:
        if uid != utterance_id:
            continue
        audio, sr = _load_audio(path)
        out = engine.push_audio(audio, sample_rate=sr)
        if out.numel() > 0:
            outputs.append(out.detach().cpu())
    tail = engine.finalize_stream()
    if tail.numel() > 0:
        outputs.append(tail.detach().cpu())
    if not outputs:
        return torch.empty((0, engine.ARTalk.basic_vae.motion_dim))
    return torch.cat(outputs, dim=0)


def run_full_raw(engine, audio_path):
    audio, sr = _load_audio(audio_path)
    if sr != 16000:
        audio = torchaudio.transforms.Resample(sr, 16000)(audio).mean(dim=0)
    else:
        audio = audio.mean(dim=0)
    audio_batch = {"audio": audio[None].to(engine.device), "style_motion": engine.style_motion}
    pred = engine.ARTalk.inference(audio_batch, with_gtmotion=False)[0]
    pred = engine._postprocess_motion(pred)
    return pred.detach().cpu()


def compare_outputs(streaming, full):
    if streaming.numel() == 0 or full.numel() == 0:
        print("Empty output; cannot compare.")
        return
    min_len = min(streaming.shape[0], full.shape[0])
    s = streaming[:min_len]
    f = full[:min_len]
    diff = (s - f).abs()
    print(f"Streaming frames: {streaming.shape[0]}")
    print(f"Full frames: {full.shape[0]}")
    print(f"Compared frames: {min_len}")
    print(f"MAE: {diff.mean().item():.6f}")
    print(f"Max error: {diff.max().item():.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", default="audio/single_utterance/audio.mp3")
    parser.add_argument("--chunks_dir", default="audio/utterance_chunks")
    parser.add_argument("--utterance_id", default=None)
    parser.add_argument("--style_id", default="default")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    engine = ARTAvatarInferEngine(load_gaga=False, fix_pose=False, device=args.device)
    if args.style_id == "default":
        engine.style_motion = None
    else:
        engine.set_style_motion(args.style_id)

    streaming = run_streaming(engine, args.chunks_dir, args.utterance_id, args.style_id)
    full = run_full_raw(engine, args.single)
    compare_outputs(streaming, full)


if __name__ == "__main__":
    main()
