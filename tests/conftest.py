import os
from pathlib import Path

os.environ.setdefault("LLMEVAL_ROOT", str(Path(__file__).resolve().parents[1]))
