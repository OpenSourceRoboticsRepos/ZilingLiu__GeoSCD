# CLAUDE.md

GeoSCD: training-free scene change detection between two images taken from different viewpoints
("Leveraging Geometric Priors for Unaligned Scene Change Detection", ICRA 2026, arXiv 2509.11292).
Nothing is trained: VGGT-1B gives depth and cameras, SAM ViT-H gives features and object masks.

## Architecture (`src/`)

- `pixel_match.py`: `run_dense_match` runs VGGT on the pair (518x518), reprojects the depth to get the
  pixel correspondence on a 512x512 grid and the occlusion mask (`compute_occlusion_mask`, Eq. 5-7).
- `framework.py`: `GeSCF.forward` compares SAM layer-17 key features at matched pixels, thresholds the
  similarity (`adaptive_threshold_function`), removes occluded pixels and keeps the SAM masks that are
  covered by more than `iou_thresh` (`utils.calculate_iou` is a containment ratio on purpose).
- `unaligned_cd_dir.py` (ChangeSim, PASLCD) and `unaligned_cd_dir_batch.py` (PSCD, multi-GPU, Retinex):
  both directions of every pair, then the union of the left mask and the warped right mask.
- `run_changesim.py`, `run_paslcd.py`, `scripts/*.sh`: loops over scenes and strides.
- `evaluations/`: mean over images of the F1 and IoU of the change class (torchmetrics, binary).
- `flow_*.py`: optical-flow ablation; needs SEA-RAFT (`sea_raft/`), which is not in the repository.

## Docker (replication)

- `Dockerfile`: Python 3.10, PyTorch 2.6 cu118; weights and data are mounted, not copied.
- `docker/fetch_data.sh <data> <weights> [PASLCD PSCD changesim]`: public downloads, no login.
- `docker/run_table.py`: one column of Table II with the released functions and arguments, with resume
  and a cache of SAM's masks; `docker/evaluate.py`: released evaluation plus an independent check.
- `docker/demo.py`: default command, 60 random PASLCD pairs, prints `[demo] RESULT: PASS|FAIL`.

```bash
docker build -t geoscd .
bash docker/fetch_data.sh <data> <weights>
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v <data>:/data:ro -v <weights>:/weights:ro -v <results>:/results geoscd
```

## Things to know

- `utils.py` loads `pretrained/sam_vit_h_4b8939.pth`; the README says `sam_vit_h.pth`.
- Run the code from `src/`: the weight paths are relative.
- A CUDA GPU is required (`.to('cuda')` is hard-coded).
