"""Prepare the published NPC reference inputs; implementation is the shared IO adapter."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chimol.plugins.smlm.sources import main

if __name__ == "__main__":
    main()
