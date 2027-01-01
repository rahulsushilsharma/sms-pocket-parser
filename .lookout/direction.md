# Direction

## Goal
Offline parser for Indian bank and card SMS: one SMS in, one JSON transaction (or DROP) out, on a phone CPU.

## Current focus
Ship the 2M/5M 1-pass INT8 ONNX extractor: it scores 97.53% on the private gold set vs 91.4% for MNN-0.3B, at 3–5 ms on Pixel 8.
Publish the draft GitHub release, merge the research branch into main, update README/model card, submit the paper.

## Out of scope
Real-inbox SMS or private data in this repo. Retraining or new architectures until the release ships.
