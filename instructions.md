**Overview**
- This guide sets up the ARTalk environment and builds the CUDA extension `diff-gaussian-rasterization` reliably on modern systems (CUDA 12.x, RTX 30/40 series).
- The repo includes a patched `setup.py` for the extension that auto-finds libcudacxx headers and supports an optional override for newer GCC.

**Prerequisites**
- NVIDIA GPU and recent driver installed.
- Miniconda/Conda available.
- Git with submodule support if cloning from scratch.

**Clone And Env**
- `git clone --recurse-submodules <repo>`
- `cd ARTalk`
- `conda env create -f environment.yml`
- `conda activate ARTalk`

If you already created the env before this update, sync it:
- `conda env update -f environment.yml --prune`

**gRPC Wrapper Quickstart (face_engine_wrapper)**
- You can run the Python gRPC wrapper with either the full ARTalk env (above) or a lightweight env.
- Lightweight env (recommended for connectivity tests):
  - `conda create -n artalk-wrap python=3.12 -y && conda activate artalk-wrap`
  - `conda install -c conda-forge numpy -y`
  - `python -m pip install "protobuf==6.31.1" "grpcio>=1.74,<2" grpcio-tools`
  - From `face_engine/`: `ARTALK_PORT=50051 METRICS_PORT=9102 python -m face_engine_wrapper.run_grpc`
  - Expect: `[ARTalk] gRPC server started on 0.0.0.0:50051` and metrics at `http://localhost:9102/metrics`.
- Full ARTalk env also works; just ensure protobuf/grpc match (see Troubleshooting below).

Wrapper health and connectivity
- Health via grpcurl (optional): `grpcurl -plaintext 127.0.0.1:50051 artalk.v1.Health/Check`
- Port check: `ss -lntp | rg 50051`
- Companion server dev stack: from `CompanionServer/` run `npm run dev:stack` to launch wrapper + Fastify together.

**CUDA Toolkit Bits In Conda**
- Install NVCC and libcudacxx (in the package `cuda-cccl`) to provide `<cuda/std/...>` headers:
  - The environment.yml now pins CUDA to 12.1 and includes `cuda-nvcc=12.1` and `cuda-cccl=12.1`.
  - If needed manually: `conda install -c nvidia cuda-nvcc=12.1 cuda-cccl=12.1`
- Headers typically land under `$(conda env)/targets/x86_64-linux/include/cuda/std/...`.

**Host Compiler (GCC) For NVCC**
- CUDA 12.1 supports GCC up to 12. If your system default GCC is newer, use one of:
  - Conda GCC 12 (no sudo):
    - `conda install -c conda-forge gxx_linux-64=12 gcc_linux-64=12`
    - `export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc`
    - `export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++`
    - `export CUDAHOSTCXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++`
  - System GCC 12:
    - `sudo apt install gcc-12 g++-12`
    - `export CC=/usr/bin/gcc-12`
    - `export CXX=/usr/bin/g++-12`
    - `export CUDAHOSTCXX=/usr/bin/g++-12`
- Fallback (not recommended): to bypass nvcc’s GCC check, set `export ALLOW_UNSUPPORTED_COMPILER=1` before building.

**GPU Arch Flag (Optional)**
- Set `TORCH_CUDA_ARCH_LIST` using decimal values (not integers):
  - RTX 4090: `export TORCH_CUDA_ARCH_LIST="8.9"`
  - RTX 30xx: `export TORCH_CUDA_ARCH_LIST="8.6"`
  - Otherwise, leave unset and PyTorch will include visible cards.

**Speed Up Builds (Optional)**
- `pip install ninja`

**Build The CUDA Extension**
- The repo includes `diff-gaussian-rasterization/` already.
- Build and install:
  - `pip install ./diff-gaussian-rasterization`
- Notes about the patched `setup.py`:
  - Auto-adds include paths for libcudacxx from: `$CONDA_PREFIX/include`, `$CONDA_PREFIX/targets/x86_64-linux/include`, `$CUDA_HOME/include`, `/usr/local/cuda[-12.x]/include`.
  - Respects `ALLOW_UNSUPPORTED_COMPILER=1` and passes `-allow-unsupported-compiler` to nvcc when set.

**Prepare Resources**
- `bash ./build_resources.sh`

**Run The Demo**
- Gradio UI: `python inference.py --run_app`
- CLI example:
  - `python inference.py -a path/to/audio.wav --shape_id mesh --style_id neutral --clip_length 750`

**Troubleshooting**
- Error: `unsupported GNU version! gcc versions later than 12 are not supported`
  - Use GCC 12 via conda or system (see Host Compiler section), or set `ALLOW_UNSUPPORTED_COMPILER=1` as a last resort.
- Error: `fatal error: cuda/std/type_traits: No such file or directory`
  - Install `cuda-cccl` in conda (see CUDA Toolkit Bits), or ensure system CUDA headers are visible. The patched build searches common include paths automatically.
- Warning: `CUDA minor version mismatch (12.6 vs 12.1)`
  - Usually fine. For fewer surprises, align CUDA toolkit with PyTorch’s CUDA (cu121 → CUDA 12.1).
- Error: `ValueError: Unknown CUDA arch (89)`
  - Use decimal form: `export TORCH_CUDA_ARCH_LIST="8.9"`, or unset the variable.

Wrapper-specific issues (protobuf/grpc)
- ImportError: `cannot import name 'runtime_version' from 'google.protobuf'`
  - Your runtime is protobuf 4.x but stubs need 5+. Fix: `python -m pip install "protobuf>=5,<7"` (we use `6.31.1`).
- VersionError: `gencode 6.31.1 runtime 5.29.5` (or similar)
  - Major versions must match. Either upgrade runtime to match stubs: `python -m pip install "protobuf==6.31.1"`;
    or regenerate stubs to your runtime (see next bullet).
- grpc version mismatch: `generated code depends on grpcio>=1.74.0`
  - Upgrade runtime: `python -m pip install "grpcio>=1.74,<2"`.
  - Or regenerate stubs pinned to your grpcio/grpcio-tools version:
    - Ensure versions: `python -m pip install "grpcio==<your_version>" "grpcio-tools==<your_version>"`
    - Regenerate from `face_engine/`:
      ```
      python -m grpc_tools.protoc -I face_engine_wrapper/protos \
        --python_out=face_engine_wrapper --grpc_python_out=face_engine_wrapper \
        face_engine_wrapper/protos/artalk_service.proto
      ```
- ECONNREFUSED from Fastify to wrapper
  - Ensure wrapper is running and listening on `ARTALK_HOST/PORT` (default `0.0.0.0:50051`).
  - Set `ARTALK_ENDPOINT=127.0.0.1:50051` in CompanionServer `.env`; verify with `ss -lntp | rg 50051`.
  - Prefer Python 3.12 for best wheel availability (numpy/grpcio).

**Verify CUDA Context**
- Check PyTorch CUDA version: `python -c "import torch; print(torch.version.cuda, torch.cuda.get_device_name(0))"`
- Check `nvcc` in env: `nvcc --version`

**Rebuild Tips**
- If you change compilers or CUDA includes, reinstall the extension:
  - `pip install --no-cache-dir --force-reinstall ./diff-gaussian-rasterization`

---

End-to-End Test (Fastify + gRPC Wrapper + UE5)

This verifies the full path: UE5 mic → Fastify (WebSocket) → gRPC wrapper (Python) → back to Fastify → UE5 client.

Prerequisites
- Node.js + npm for the Fastify CompanionServer (in its own repo).
- Python 3.10+ for `face_engine_wrapper` (this repo includes it at `face_engine_wrapper/`).
- Optional: GPU + ARTalk assets. If missing, the wrapper emits zeros (still exercises the pipeline).

1) Start the Python gRPC wrapper
- In repo root (where `face_engine_wrapper/` lives):
  - Option A (unbounded queues, dev default):
    - `METRICS_PORT=9102 python -m face_engine_wrapper.run_grpc`
  - Option B (apply true backpressure without drops):
    - `METRICS_PORT=9102 MAX_SERVER_OUT_FRAMES=64 python -m face_engine_wrapper.run_grpc`
- Notes:
  - Server binds to `0.0.0.0:50051` by default; override with `ARTALK_HOST`/`ARTALK_PORT`.
  - Metrics at `http://localhost:9102/metrics`.
  - Default rig mapping is `arkit`. A client may provide `rig_profile` in `StartRequest`.

2) Start the Fastify CompanionServer (separate repo)
- In the CompanionServer directory:
  - `ARTALK_ENDPOINT=127.0.0.1:50051 npm run start:dev`
- This process bridges UE5 WS ↔ gRPC. It forwards mic audio to ARTalk and `MotionFrame` messages back to UE5 as `type: 'blendshapes'`.

3) Connect a UE5 client
- Configure the UE5 project to connect its WebSocket to the Fastify server (refer to the CompanionServer README for the exact WS URL and headers, typically `ws://<host>:<port>/...`).
- Start streaming mic audio from UE5. Speak a few sentences to generate motion.

4) Verify data flow
- In CompanionServer logs: you should see ARTalk connection established and periodic `blendshapes` messages forwarded to the UE5 client.
- In the Python wrapper metrics (`curl http://localhost:9102/metrics`):
  - `sessions_started_total` increments when the stream begins.
  - `audio_frames_ingested_total` increases continuously while you speak.
  - `motion_frames_emitted_total` increases as frames are produced.
  - `frames_per_sec{session_id=...}` stabilizes near your target (e.g., ~25 FPS), depending on client consumption.
  - Latency: check `end_to_end_latency_ms` histogram.

5) Optional: rig mapping profile
- If the client supports it, pass `StartRequest.rig_profile` (e.g., `arkit`, `a2f`, or a custom JSON path pointing to a mapping file on the server).
- Check `rig_profile_sessions_total{profile=...}` in metrics to confirm it was applied.

6) Troubleshooting tips
- No motion or zero coefficients:
  - Expected if `torch`/ARTalk assets aren’t installed; the wrapper emits zeros by design for pipeline validation.
  - If assets are present, ensure the `ARTalk` environment is activated and GPU is visible to PyTorch.
- Slow/lagging client:
  - With `MAX_SERVER_OUT_FRAMES` set, outbound enqueues block to apply backpressure (no drops). If unset, queues are unbounded; watch memory and `out_queue_depth`.
- Connectivity:
  - Verify `ARTALK_ENDPOINT` in CompanionServer, and `ARTALK_HOST`/`ARTALK_PORT` in the Python server if you changed defaults.
