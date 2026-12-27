import sys
from pathlib import Path

# Let the tests run from a checkout that has not been installed.
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
