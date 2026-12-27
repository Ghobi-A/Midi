import os
import sys
from pathlib import Path

# Let the tests, and the commands they start, run from a checkout that has not
# been installed. When the tests are copied elsewhere to check a wheel there is
# no src folder, so they use the installed package.
SRC = Path(__file__).resolve().parent / "src"
if SRC.is_dir():
    sys.path.insert(0, str(SRC))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(SRC), os.environ.get("PYTHONPATH")))
    )
