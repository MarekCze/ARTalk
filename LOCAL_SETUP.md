Local Setup Guide (Quick)

Prereqs
- Linux with Conda (Miniconda/Anaconda)
- CUDA GPU recommended (CUDA 12.1 per environment.yml)
- ffmpeg available in env (provided via conda)

One‑shot setup
- cd ARTalk
- bash scripts/setup_artalk.sh --yes
  - Creates/updates `ARTalk` conda env
  - Installs GAGAvatar rasterizer (diff‑gaussian‑rasterization)
  - Downloads model assets (confirm FLAME license prompt)

Run the demo
- conda activate ARTalk
- GUI: python inference.py --run_app
- CLI: python inference.py -a demo/eng1.wav -s natural_0 --clip_length 500

CPU fallback (slow, mesh‑only)
- Use: python inference.py -a demo/eng1.wav -s natural_0 --device cpu --no_gaga
- Note: pytorch3d and some features may require GPU builds; for reliable results use a CUDA‑enabled GPU as per environment.yml.

Troubleshooting
- If GAGAvatar import fails, add `--no_gaga` to use the default mesh renderer.
- If ports are blocked on Hugging Face Spaces, run locally and set `server_port` in `inference.py` if needed.

