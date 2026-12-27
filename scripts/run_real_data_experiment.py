#!/usr/bin/env python
"""Run the real-corpus experiment. Same as ``creative-audio-lab experiment``.

Kept so the documented commands also work from a checkout that is not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from creative_audio_lab.commands.run_experiment import main

if __name__ == "__main__":
    raise SystemExit(main())
