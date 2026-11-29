# Cow Queue Vision — YOLO milking-queue counter with a Queue Monitor dashboard

> Reworked edition of [CAETEC ~ Cow Queue Analysis](https://github.com/salgue441/cow-project) by Carlos Salguero and team (MIT, see `LICENSE.md`).

## What changed in this edition

- **New front end: Milking Queue Monitor** (`dashboard/`). Live cow count with capacity ring and status, latest annotated camera frame, today's queue curve against the typical curve for each time of day, a weekday × hour heatmap of busy times, automatically detected busy sessions (start, end, duration, peak), detection-confidence warning, and adjustable capacity / busy thresholds. Works with the live detector log, any CSV you drop on it, or a bundled synthetic sample.
- **Detector improvements** (`deployment/script.py`): writes every count to `logs/occupancy.csv` and the latest annotated frame to `logs/latest.jpg`; S3 upload is now optional (keeps working offline); confidence threshold, model path and camera source are configurable; a failed camera read no longer spins the CPU in a tight loop.
- `docker compose up -d` in `deployment/` now starts the detector **and** the dashboard (port 8080).
- Removed IDE folders (`.idea/`, `.vscode/`).

```bash
# try the dashboard with sample data
python dashboard/server.py            # → http://localhost:8080
python dashboard/make_sample_log.py   # refresh the synthetic sample (last 14 days)
```

---

# CAETEC ~ Cow Queue Analysis (original README)

Automated cow detection and counting system for dairy farm queue monitoring using computer vision, with snapshots taken at 5-minute intervals.

![banner](readme/images/banner.jpg)

## 🎯 Overview

This project implements an automated cow counting system using YOLOv8 object detection to monitor milking queue occupancy in dairy farms. The system captures images every 5 minutes, detects individual cows, and maintains detailed queue occupancy logs.

## ⭐ Highlights

- **Automated Monitoring**: captures queue images every 5 minutes.
- **Precise Detection**: 95% accuracy in cow counting using YOLOv8.
- **Production Ready**: containerized deployment with <3s processing time.
- **Cloud Integration**: AWS S3 for image storage

## 📁 Project Overview

```{bash}
.
├── CRISP-DM/            # Complete project development documentation
│   └── README.md        # Detailed CRISP-DM methodology documentation
├── deployment/          # Production deployment configuration
│   └── README.md        # Deployment guide and configuration
├── docs/                # Additional documentation
├── notebooks/           # Development notebooks
│   ├── yolo/            # Production YOLOv8 implementation
│   ├── research/        # Model experiments
│   └── analysis/        # Data investigation and analysis
└── scripts/             # Utility scripts
```

## 🚀 Quick Start

1. Clone the repository
2. Follow the deployment guide in `deployment/README.md`
3. For development details, see `CRISP-DM/README.md`
4. Deployment repo: [Cow Cattle Classification](https://github.com/salgue441/caetec-cow-classification)

## 📫 Contact

For questions or support, please open an issue in the repository.
