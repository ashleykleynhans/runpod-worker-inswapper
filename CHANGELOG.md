# Changelog

All notable changes to this project will be documented in this file.

## [7.2.3] - 2026-12-28

### Security
- Run workflow lockfile verification before all other CI jobs and lock the verify action
- Trigger CI when workflow files change

### Changed
- Refresh uv.lock transitive dependencies (boto3, botocore, cuda-pathfinder, fastapi, fastapi-cli, httpcore2, httpx2, imageio, pygments, s3transfer)
- Keep PyTorch 2.14.1 and torchvision 0.29.1 as the latest cu130 releases
- Keep python-dotenv 1.2.4 because 1.2.5 was published within the 3-day cooldown

## [7.2.2] - 2026-12-23

### Security
- Add GitHub Actions workflow dependency lockfile at `.github/workflows/actions.lock`
- Pin workflow actions to their latest releases (checkout 7.0.1, setup-python 7.1.0, setup-uv 10.4.2, setup-buildx-action 4.4.1, login-action 4.8.0, upload-artifact 7.0.2)

## [7.2.1] - 2026-12-23

### Changed
- Bump onnx from 1.23.2 to 1.24.0
- Bump protobuf from 7.37.0 to 7.37.1
- Raise insightface minimum from 2.1 to 2.2
- Refresh uv.lock transitive dependencies (boto3, botocore, filelock, python-multipart, starlette, typer)
- Bump uv from 0.13.15 to 0.14.0 in the Docker image, docker-bake, and CI
- Keep PyTorch 2.14.1 and torchvision 0.29.1 as the latest cu130 releases

## [7.2.0] - 2026-12-23

### Security
- Upgrade PyTorch from 2.6.0 to 2.14.1 and torchvision from 0.21.0 to 0.29.1 to address PyTorch Dependabot advisories including CVE-2026-24747
- Upgrade onnxruntime and onnxruntime-gpu from 1.26.0 to 1.32.0 and remove the Dependabot ignore for 1.27+
- Keep Pillow at 13.0.0 because CVE-2026-137940 has no patched release yet

### Changed
- Move the worker to a CUDA 13.0.3 base image with PyTorch cu130 wheels and restrict Runpod allowedCudaVersions to 13.0-13.4
- Remove the unused torchaudio dependency

## [7.1.1] - 2026-12-21

### Changed
- Bump PyYAML from 6.0.4 to 6.0.5
- Bump tqdm from 4.70.1 to 4.70.2
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.1.0] - 2026-12-21

### Changed
- Migrate the project fully to uv with `pyproject.toml`, `uv.lock`, and `uv sync` in the Dockerfile, CI, and docs
- Replace `requirements.txt` and `uv.toml` with uv project configuration in `pyproject.toml`
- Select `onnxruntime` (cpu extra) or `onnxruntime-gpu` (gpu extra) explicitly and pin PyTorch to the cu124 index on Linux
- Pass explicit `CUDAExecutionProvider` with `CPUExecutionProvider` fallback to ONNX swapper and embedding converter sessions
- Point Dependabot at the uv ecosystem and start the container with the project virtualenv Python

## [7.0.26] - 2026-12-18

### Changed
- Switch dependency installation from pip to uv in the Dockerfile, CI, and testing docs
- Enforce a 3-day minimum package age with uv `exclude-newer` (Dockerfile and `uv.toml`)
- Pin uv to 0.13.15 in the Docker image and CI (0.14.0 is newer than the 3-day cutoff)
- Install PyTorch via uv's `--torch-backend` so the 3-day `exclude-newer` cutoff works with the cu124 index

## [7.0.25] - 2026-12-17

### Fixed
- Move the `python3.12 --version` check into the update-alternatives layer so the Runpod Hub build scanner no longer stops the build

## [7.0.24] - 2026-12-16

### Fixed
- Match FaceFusion 3.10.0 alphaface_256 weight blending by using the raw target embedding

## [7.0.23] - 2026-12-14

### Changed
- Bump protobuf from 7.36.2 to 7.37.0
- Bump runpod from 2.4.1 to 2.5.0
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.0.22] - 2026-12-07

### Changed
- Bump runpod from 2.4.0 to 2.4.1
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.0.21] - 2026-11-23

### Fixed
- Retry apt downloads and the deadsnakes PPA install so builds survive transient Launchpad 503s
- Re-release 7.0.20 as 7.0.21 because the 7.0.20 build failed during the Launchpad outage

### Changed
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.0.20] - 2026-11-23

### Fixed
- Re-release the 7.0.19 image as 7.0.20 because the Runpod Hub build failed while Launchpad was unavailable

### Changed
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.0.19] - 2026-11-23

### Changed
- Bump opencv-python from 5.0.0.93 to 5.1.0.95
- Bump PyYAML from 6.0.3 to 6.0.4
- Bump runpod from 2.2.1 to 2.4.0
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.0.18] - 2026-11-16

### Changed
- Bump numpy from 2.5.4 to 2.5.5
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.0.17] - 2026-11-13

### Changed
- Bump runpod from 1.12.0 to 2.2.1
- Keep onnxruntime at 1.26.0, torch/torchvision at 2.6.0/0.21.0, and the CUDA 12.4.1 base image since newer releases require CUDA 13

## [7.0.16] - 2026-11-02

### Changed
- Bump pytest from 9.1.1 to 9.2.0
- Keep onnxruntime at 1.26.0, and torch/torchvision at 2.6.0/0.21.0 since newer releases require CUDA 13, which is incompatible with the CUDA 12.4 base image

## [7.0.15] - 2026-10-23

### Changed
- Bump Pillow from 12.3.0 to 13.0.0
- Bump pytest-mock from 3.16.0 to 3.17.0
- Keep onnxruntime at 1.26.0 since 1.27+ requires CUDA 13, which is incompatible with the CUDA 12.4 base image

## [7.0.14] - 2026-10-13

### Changed
- Bump numpy from 2.5.3 to 2.5.4
- Bump onnx from 1.23.1 to 1.23.2

## [7.0.13] - 2026-10-05

### Changed
- Bump insightface from 2.0 to 2.1
- Bump lmdb from 2.3.0 to 3.0.0
- Bump onnx from 1.23.0 to 1.23.1
- Bump python-dotenv from 1.2.3 to 1.2.4

## [7.0.12] - 2026-09-28

### Fixed
- Add CUDA 13.4 to Runpod allowedCudaVersions for broader supply

## [7.0.11] - 2026-09-28

### Changed
- Bump onnx from 1.22.0 to 1.23.0
- Bump pytest-mock from 3.15.1 to 3.16.0

## [7.0.10] - 2026-09-21

### Changed
- Bump protobuf from 7.36.1 to 7.36.2

## [7.0.9] - 2026-09-14

### Fixed
- Expand Runpod allowedCudaVersions to 12.4-13.3 for broader supply

## [7.0.8] - 2026-09-14

### Fixed
- Switch Runpod Hub test GPU from RTX 4090 to L4 for non-Blackwell 4090/A5000/L4 coverage (RTX 4090 had no supply on 12.4-12.9)

## [7.0.7] - 2026-09-14

### Fixed
- Expand Runpod allowedCudaVersions from 12.4 only to 12.4-12.9 for 4090 supply (single 12.4 had no instances, fallback Blackwell incompatible)

## [7.0.6] - 2026-09-14

### Fixed
- Revert Runpod Hub GPU pool to AMPERE_24,ADA_24 (non-Blackwell), keeps RTX 4090 coverage via ADA_24 while removing extra 48/80 pools

## [7.0.5] - 2026-09-14

### Fixed
- Restrict Runpod deployment to CUDA 12.4 only to prevent Blackwell and other CUDA 13 GPUs which are incompatible with 12.4 base image

## [7.0.4] - 2026-09-14

### Fixed
- Broaden Runpod Hub deployment GPU types for supply constraints (AMPERE_24,AMPERE_48,AMPERE_80,ADA_24,ADA_48) and switch Hub test GPU from L4 to RTX 4090 for better availability

## [7.0.3] - 2026-09-14

### Fixed
- Downgrade onnxruntime from 1.29.0 to 1.26.0 for CUDA 12.4 compatibility (1.29.0 still requires CUDA 13 and fails with libcublasLt.so.13 missing)

## [7.0.2] - 2026-09-14

### Fixed
- Downgrade onnxruntime from 1.30.0 to 1.29.0 for CUDA 12.4 compatibility (1.30.0 requires CUDA 13 and fails with libcublasLt.so.13 missing)

## [7.0.1] - 2026-09-14

### Changed
- Bump numpy from 2.5.2 to 2.5.3
- Bump onnxruntime from 1.29.0 to 1.30.0
- Bump tqdm from 4.70.0 to 4.70.1
- Bump insightface from 1.0.1 to 2.0

## [7.0.0] - 2026-09-07

### Added
- alphaface_256 model from FaceFusion 3.9.0 (direct embedding, arcface_128 template)
- Example script for alphaface_256

## [6.0.26] - 2026-09-07

### Changed
- Bump protobuf from 7.36.0 to 7.36.1

## [6.0.25] - 2026-08-24

### Changed
- Use Python 3.12 from the deadsnakes PPA instead of Ubuntu 22.04's Python 3.10
- Bump numpy to 2.5.2, scipy to 1.18.1, scikit-image to 0.26.0, onnxruntime to
  1.29.0, and protobuf to 7.36.0 (these require Python 3.11+)

## [6.0.24] - 2026-08-17

### Changed
- Bump all Python dependencies to latest versions compatible with Python 3.10

## [6.0.23] - 2026-08-01

### Fixed
- Fix Runpod Hub tests hanging: symlink insightface models from local checkpoints
  to prevent auto-download in environments without network volume cache
- Use absolute path for insightface model root to avoid CWD dependency

## [6.0.21] - 2026-08-01

### Added
- CUDA 13.1, 13.2, and 13.3 to allowed versions in hub.json and tests.json

## [6.0.19] - 2026-07-21

### Changed
- Bump runpod SDK from 1.10.1 to 1.11.0
- Bump actions/setup-python from 6 to 7

## [6.0.18] - 2026-07-13

### Changed
- Switch Hub test GPU from RTX 4090 to L4 for better availability

## [6.0.17] - 2026-07-13

### Changed
- Bump runpod SDK from 1.7.10 to 1.10.1

### Added
- CUDA 13.0 and 12.9 to allowed versions in hub.json and tests.json

## [6.0.16] - 2026-07-08

### Fixed
- Docker build: download models to temp cache dir before repo clone, then move into place
- CodeFormer weights: use cached downloads instead of separate wget calls

## [6.0.15] - 2026-07-08

### Fixed
- Models downloaded to /checkpoints/ instead of workspace during Docker build
- download_models.py now accepts an optional CLI arg for the target root directory

## [6.0.14] - 2026-07-08

### Fixed
- Improve error handling to always include full traceback in responses
- clean_up_temporary_files silently handles OS errors on locked files

## [6.0.13] - 2026-07-08

### Fixed
- Hyperswap broken: embedding_norm is scalar, use normed_embedding instead
- Ghost models: skip target L2-normalization in balance_embedding

## [6.0.12] - 2026-07-08

### Added
- Face mask controls: face_mask_blur and face_mask_padding API params
- Face selector: mode, order, gender, age range API params
- select_faces() utility for filtering/sorting detected faces
- Gender and age filtering via insightface buffalo_l attributes

## [6.0.11] - 2026-07-08

### Added
- hyperswap_1a/1b/1c_256 and hififace_unofficial_256 models
- mtcnn_512 warp template for hififace
- crossface_hififace embedding converter

### Fixed
- Use raw .embedding instead of .normed_embedding matching FaceFusion
- Handle hyperswap reversed ONNX inputs (embedding first)

## [6.0.10] - 2026-07-08

### Changed
- Fork FaceFusion's full pipeline: cv2.estimateAffinePartial2D + RANSAC warp
- Add per-model warp templates (arcface_128, arcface_112_v1, ffhq_512)
- Replace insightface diff-mask paste-back with FaceFusion box-mask + alpha blend
- Fix ghost models to use arcface_112_v1 template (not arcface_128)
- 100% test coverage (135 passed, 4 skipped)

## [6.0.9] - 2026-07-08

### Changed
- Move CodeFormer weight downloads into scripts/download_models.py
- check_ckpts() now validates instead of downloading on the fly
- Remove basicsr scipy dependency from requirements

## [6.0.7] - 2026-07-08

### Fixed
- Pin runpod SDK to version 1.7.10, because 1.10.1 is not picking upjobs from the queue and they just remain on IN_QUEUE status.

## [6.0.6] - 2026-07-08

### Fixed
- Fix UnboundLocalError in download_models.py

### Added
- OCI image labels and annotations in Dockerfile and docker-bake.hcl

## [6.0.5] - 2026-07-08

### Changed
- Consolidate all face swapper models into checkpoints/face_swapper/
- Replace Dockerfile wget downloads with scripts/download_models.py (tqdm)
- Cache model downloads layer before repo clone for faster rebuilds

## [6.0.4] - 2026-07-08

### Fixed
- Rename error 'output' field to 'traceback' to avoid Runpod wrapper collision
- Restore runpod SDK pin to >=1.10.0

## [6.0.3] - 2026-07-08

### Fixed
- Remove refresh_worker from error responses to prevent silent failures
- Add handler catch-all try/except for unhandled exceptions

## [6.0.2] - 2026-07-07

### Fixed
- Bypass insightface ModelRouter for non-128x128 swapper models with custom _SwapperModel
- Add proper error handling for invalid ONNX, corrupt initializers, and inference failures

## [6.0.1] - 2026-07-07

### Fixed
- Pin runpod to 1.7.10 to fix refresh_worker swallowing error output
- Fix example script data paths for __file__-relative resolution
- Fix util.py COMPLETED status handling for missing output

## [6.0.0] - 2026-07-06

### Added
- Support for 8 additional face swap models from FaceFusion
- `face_swapper_model` parameter for model selection (9 models available: blendswap_256, ghost_1/2/3_256, inswapper_128/128_fp16, simswap_256/unofficial_512, uniface_256)
- `face_swapper_resolution` parameter for quality control (128x128 to 1024x1024)
- `face_swapper_weight` parameter for blend control (0.0-1.0)
- FP16 model support for faster inference (inswapper_128_fp16)
- Lazy model loading for efficient memory usage

### Changed
- Docker image size increased to ~10GB (includes all 9 models)

### Backward Compatibility
- All existing API requests work unchanged (default: inswapper_128 at 512x512)
- No breaking changes to API schema
