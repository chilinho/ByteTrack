# ByteTrack — Runtime Profiling and Association Analysis

**Experimental research on multi-object tracking, computational efficiency, and data association.**

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository extends the original [ByteTrack](https://github.com/ifzhang/ByteTrack) implementation (ECCV 2022) with a fine-grained profiling and analysis framework for studying the computational cost and internal behavior of multi-object tracking (MOT).

My work focuses on instrumenting the tracker, collecting quantitative evidence about its association stages, and establishing an experimental foundation for investigating more efficient association mechanisms. Rather than proposing a new tracking algorithm at this stage, I study how the existing algorithm behaves in practice and identify opportunities for future research.

**Research areas:** Computer Vision · Multi-Object Tracking · Data Association · Algorithm Profiling · Efficient AI

## 1. Research motivation

ByteTrack associates high-confidence detections first, then uses lower-confidence detections to match remaining tracks. This design helps retain information that would otherwise be discarded by a confidence threshold.

I wanted to investigate three questions:

1. Which stages of the tracker account for most of its execution time?
2. How often does the low-confidence association stage contribute additional matches, and what is its computational cost?
3. Which components should be prioritized when exploring graph-based or learning-based association methods under a limited computational budget?

## 2. My contributions

### Fine-grained runtime instrumentation

I instrumented `BYTETracker.update()` using Python's `time.perf_counter()` to measure the following stages separately:

- Detection preprocessing and confidence-based separation.
- First association: Kalman prediction, matching against high-confidence detections, and matched-track updates.
- Second association: matching remaining eligible tracks with low-confidence detections.
- Association and handling of unconfirmed tracks.
- New track initialization.
- Global track-state updates and duplicate removal.

This instrumentation separates tracker computation from detector inference and provides both a per-update trace and aggregate runtime statistics.

### Association and track-lifecycle analysis

In addition to runtime, I added counters for high- and low-confidence detections, first- and second-stage matches, unconfirmed matches, newly initialized tracks, lost and removed tracks, and output trajectories.

The instrumentation exposes three interfaces for subsequent analysis:

```python
# After processing a sequence using the instrumented BYTETracker:
timing = tracker.get_timing_stats()
counts = tracker.get_count_stats()
frame_history = tracker.get_frame_stats_history()
```

The first two return totals and per-update averages; the third provides the recorded statistics for individual tracker updates.

### Experimental logging and export

I extended the demo pipeline to support:

- Human-readable runtime and association summaries in the console.
- CSV export of per-update measurements for plotting and further analysis.
- JSON export of aggregate timings, counters, and selected experiment metadata.
- A `--tracker_tag` argument to distinguish experimental tracker variants in the exported summaries.

These features provide the infrastructure for future comparative experiments without requiring manual extraction of metrics from logs.

### Runtime compatibility and experiment documentation

I adapted NumPy data types in the tracking and matching code, including contiguous `float64` buffers for `cython_bbox`, and separated optional ONNX dependencies from the core installation requirements. I also documented a CPU-based experiment with a pretrained YOLOX checkpoint and analyzed the resulting runtime and association statistics.

## 3. Experimental workflow

```mermaid
flowchart TD
    A[Video frames] --> B[YOLOX detector]
    B --> C[Detection preprocessing]
    subgraph T[Instrumented ByteTrack update]
        C --> D[First association: high-confidence detections]
        D --> E[Second association: low-confidence detections]
        E --> F[Unconfirmed tracks]
        F --> G[New track initialization]
        G --> H[Global state update]
    end
    H --> I[Output trajectories]
    T -.-> J[Per-update timings and counters]
    J --> K[CSV trace]
    J --> L[JSON summary]
    J --> M[Console report]
```

The YOLOX detector and the underlying two-stage association algorithm come from the upstream project. My contribution is the experimental instrumentation, the analysis infrastructure, and the investigation of the measured behavior.

## 4. Preliminary experimental results

The following results are taken from my [ByteTrack Timing Report](bytetrack_timing_report.docx), dated **March 29, 2026**.

### Experimental setup

| Parameter | Configuration |
| --- | --- |
| Input sequence | `videos/palace.mp4` |
| Device | CPU |
| Detector | YOLOX-X, pretrained checkpoint |
| Experiment configuration | `exps/default/yolox_x.py` |
| Checkpoint path | `pretrained/yolox_x.pth` |
| Recorded tracker updates | 329 |

### Tracker runtime

| Stage | Mean runtime per update |
| --- | ---: |
| Preprocessing | 0.442 ms |
| **First association** | **4.494 ms** |
| Second association | 1.084 ms |
| Unconfirmed-track handling | 0.132 ms |
| New track initialization | 0.030 ms |
| State update | 0.419 ms |
| **Total tracker runtime per update** | **6.610 ms** |
| **Cumulative tracker runtime** | **2.175 s** |

Relative to the recorded mean total tracker runtime:

```text
First association    4.494 ms  |####################| 68.0%
Second association   1.084 ms  |#####               | 16.4%
Other measured work  1.023 ms  |#####               | 15.5%
```

Percentages are approximate because the source measurements are rounded. The total timer also covers small intervals outside the separately measured stages.

### Association and track-lifecycle statistics

| Metric | Mean per update |
| --- | ---: |
| High-confidence detections | 16.11 |
| Low-confidence detections | 27.11 |
| First-stage matches | 14.84 |
| **Second-stage matches** | **2.73** |
| Unconfirmed-track matches | 0.16 |
| New tracks | 0.26 |
| Newly lost tracks | 0.26 |
| Removed tracks | 0.29 |
| Output tracks | 17.78 |

### Key findings

**The first association is the main computational cost within the tracker.** It accounts for approximately 68% of the recorded mean tracker-update time. This makes the first association stage a natural target for further computational analysis and optimization.

**The low-confidence branch contributes additional matches at a relatively low computational cost.** In this run, the second association stage produced an average of 2.73 matches per update while taking approximately 1.084 ms. These observations provide direct evidence that the second branch is being used; they do not establish that every match is correct or that tracking accuracy improves.

**Track-lifecycle counters provide a basis for investigating trajectory continuity.** The recorded rates of track creation, loss, and removal motivate a future evaluation of identity preservation with annotated data.

> **Scope of the results:** The measurements concern the instrumented `BYTETracker.update()` computation, not the complete YOLOX detection-and-tracking pipeline. The demo calls the tracker only when detector outputs are available, so 329 refers to recorded tracker updates rather than necessarily every decoded video frame. These preliminary results describe one CPU run on one sequence; no speedup over upstream ByteTrack or improvement in tracking accuracy is claimed.

## 5. Code samples — where to review my work

| File | Relevant contribution |
| --- | --- |
| [`yolox/tracker/byte_tracker.py`](yolox/tracker/byte_tracker.py) | Core instrumentation: stage timers, counters, aggregate statistics, per-update history. Start with `BYTETracker.update()` and the statistics methods. |
| [`tools/demo_track.py`](tools/demo_track.py) | `log_tracker_statistics()`, `write_tracker_statistics()`, `write_tracker_summary()`, and the `--tracker_tag` argument. |
| [`yolox/tracker/matching.py`](yolox/tracker/matching.py) | NumPy and `cython_bbox` compatibility changes in matching utilities. |
| [`requirements.txt`](requirements.txt) / [`requirements-onnx.txt`](requirements-onnx.txt) | Separation of core and optional ONNX dependencies. |
| [`first_training_command.json`](first_training_command.json) | Recorded command and configuration for the local pretrained CPU demo (inference, not model training). |
| [`bytetrack_timing_report.docx`](bytetrack_timing_report.docx) | Recorded measurements and experimental interpretation. |

For a focused code review, the first two files contain the main research-oriented additions.

## 6. Reproduce the CPU profiling experiment

### Prerequisites and installation

Use a Python environment with compatible PyTorch and torchvision builds, Git, and the compiler tools required by the native Python extensions. The following is a suggested installation procedure based on the repository's existing dependencies and setup configuration; exact package versions from the reported experiment were not archived.

```bash
git clone https://github.com/chilinho/ByteTrack.git
cd ByteTrack

python -m venv .venv
source .venv/bin/activate  # Linux / macOS

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install cython
python -m pip install 'git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI'
python -m pip install cython_bbox
python -m pip install -e . --no-build-isolation
```

Optional ONNX export/runtime dependencies can be installed separately if required:

```bash
python -m pip install -r requirements-onnx.txt
```

### Prepare the inputs

The demo requires the `palace.mp4` video and a compatible pretrained YOLOX-X checkpoint. The video is present in the supplied repository snapshot, but the checkpoint is not bundled. Obtain the matching weights from the [original YOLOX project](https://github.com/Megvii-BaseDetection/YOLOX) and place them under `pretrained/yolox_x.pth`.

```text
ByteTrack/
├── pretrained/
│   └── yolox_x.pth
└── videos/
    └── palace.mp4
```

### Run the experiment

The following command reproduces the configuration recorded in `first_training_command.json`, with an explicit label added for the exported metrics:

```bash
python tools/demo_track.py video \
    --device cpu \
    -f exps/default/yolox_x.py \
    -c pretrained/yolox_x.pth \
    --path videos/palace.mp4 \
    --tracker_tag baseline \
    --save_result
```

No GPU is required for this configuration. The command runs pretrained inference and tracking; it does not train the detector.

### Inspect the outputs

For a completed video run with tracker updates, the demo saves the tracking results and profiling files under the experiment's `track_vis/` directory (by default, `YOLOX_outputs/yolox_x/track_vis/`):

```text
track_vis/
├── <timestamp>/
│   └── palace.mp4
├── <timestamp>.txt
├── <timestamp>_tracker_stats.csv
└── <timestamp>_tracker_summary.json
```

The CSV records tracker-update identifiers, stage runtimes in milliseconds, and counts. The JSON contains aggregate statistics (timings in seconds), selected experiment metadata, and the tracker tag. The original report is included, but its corresponding raw CSV and JSON files were not included in the supplied snapshot. The commands above are intended to regenerate the outputs, not to guarantee identical measurements on different hardware.

## 7. Limitations and future research

This project is an exploratory experimental extension. The recorded experiment does not yet include a controlled comparison against an uninstrumented baseline, repeated trials, detector-only and end-to-end latency measurements, or ground-truth tracking evaluation. The CPU model, exact checkpoint checksum, and dependency versions are also not recorded in the report. Profiling overhead and functional equivalence to upstream ByteTrack remain to be quantified.

My next research directions are:

- **Controlled benchmarking:** compare the instrumented tracker with upstream ByteTrack, measure profiling overhead, and report runtime distributions across repeated runs.
- **Tracking-quality evaluation:** use annotated MOT17/MOT20 sequences and report HOTA, MOTA, IDF1, and identity switches alongside runtime.
- **Association ablation:** assess the contribution of the low-confidence branch to identity preservation and tracking accuracy.
- **Graph-based association:** investigate lightweight graph representations of track-detection relationships and explore whether graph neural networks can improve association under a constrained computational budget.
- **Reproducibility:** publish raw measurement traces, environment versions, checkpoint identifiers, and automated tests of the instrumentation.

Graph-based association and GNN experiments are proposed future work, not implemented contributions or demonstrated improvements in this repository.

## 8. Original work and acknowledgements

This project builds on **ByteTrack: Multi-Object Tracking by Associating Every Detection Box**, by Yifu Zhang, Peize Sun, Yi Jiang, Dongdong Yu, Fucheng Weng, Zehuan Yuan, Ping Luo, Wenyu Liu, and Xinggang Wang, presented at ECCV 2022.

- Original implementation: [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack)
- Research paper: [arXiv:2110.06864](https://arxiv.org/abs/2110.06864)
- Original detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)

I acknowledge the original authors and the upstream projects credited by ByteTrack, including FairMOT, TransTrack, and JDE-Cpp. The original tracking architecture, detector, training pipeline, and published benchmark results belong to their respective authors. My work is limited to the experimental extensions and analysis described above.

```bibtex
@inproceedings{zhang2022bytetrack,
  title     = {ByteTrack: Multi-Object Tracking by Associating Every Detection Box},
  author    = {Zhang, Yifu and Sun, Peize and Jiang, Yi and Yu, Dongdong and
               Weng, Fucheng and Yuan, Zehuan and Luo, Ping and Liu, Wenyu and
               Wang, Xinggang},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2022}
}
```

## License

The original MIT license and copyright notice are retained in [LICENSE](LICENSE).
