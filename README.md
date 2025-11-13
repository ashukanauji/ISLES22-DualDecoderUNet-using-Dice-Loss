# Single Encoder + Dual Decoder U-Net for ISLES'22

This repository contains a modular implementation of a Single Encoder + Dual Decoder U-Net
for lesion segmentation from the ISLES'22 dataset. It mirrors the full script you provided,
split into clean modules for easier reuse and GitHub publishing.

Files:
- src/model.py — model architecture and dice loss/metric
- src/data_generator.py — Keras Sequence data generator (patient-slice batching)
- src/utils.py — helper functions (crop/pad, patient-slice map builder)
- src/train.py — training script which uses the modules and preserves patient-level splitting
- requirements.txt, .gitignore, run.sh

Edit paths or set environment variables `ISLES_RAW` and `ISLES_DERIV` before running.
