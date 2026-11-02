"""Locate the active Python installation's Tcl/Tk scripts before creating a window."""

import os
from pathlib import Path
import sys
import _tkinter


def configure_tk_runtime():
    """Fill missing library settings from matching, installed Tcl/Tk directories.

    Virtual environments can omit Tcl's script search path even when the base
    interpreter includes the scripts. Respect explicit user settings and leave
    discovery unchanged when this interpreter's scripts are unavailable.
    """
    if sys.platform != 'win32':
        return
    roots = dict.fromkeys((Path(sys.base_prefix), Path(sys.prefix)))
    libraries = (
        ('TCL_LIBRARY', 'tcl' + _tkinter.TCL_VERSION, 'init.tcl'),
        ('TK_LIBRARY', 'tk' + _tkinter.TK_VERSION, 'tk.tcl'),
    )
    for variable, directory, entry in libraries:
        if variable in os.environ:
            continue
        for root in roots:
            candidate = root / 'tcl' / directory
            if (candidate / entry).is_file():
                os.environ[variable] = str(candidate)
                break
