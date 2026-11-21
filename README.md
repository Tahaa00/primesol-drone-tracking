# PrimeSol: real-time drone detection + tracking

CF Hackathon 2026, Fara Technologies challenge. Detect drones at high FPS and keep a consistent ID per drone.

Pipeline: YOLO11 detector → BoT-SORT/ByteTrack → re-ID gallery for re-entry → MOT eval.

Start with [AGENTS.md](AGENTS.md). Results: [docs/RESULTS.md](docs/RESULTS.md).

Synthetic drone clips (double-click `START_SYNTH.bat`): [synth/README.md](synth/README.md).

After cloning, turn the commit hook on once: `git config core.hooksPath .githooks` (every commit then needs an entry in `PRESENTATION_LOG.md`, see `AGENTS.md` §1).
