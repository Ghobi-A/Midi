#!/usr/bin/env python
"""Train the Transformer melody model. Same as ``creative-audio-lab train-transformer``.

Kept so the documented commands also work from a checkout that is not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from creative_audio_lab.commands.train_transformer import main

if __name__ == "__main__":
    raise SystemExit(main())
