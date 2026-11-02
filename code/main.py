"""Integrated entry point: python main.py."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Ccode'))

if __name__ == '__main__':
    from avp.cli import main
    main()
