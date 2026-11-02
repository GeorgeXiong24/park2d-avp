"""Run python GUI.py to open the workbench; generation and training use separate processes."""

from pathlib import Path
import multiprocessing
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Ccode'))

if __name__ == '__main__':
    multiprocessing.freeze_support()
    from avp.gui import main
    main()
