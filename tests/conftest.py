"""Lets the tests import the scripts, which are not part of the installed
package."""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path[:0] = [
    str(ROOT / folder)
    for folder in ('training', 'data_prep', 'evaluation', 'hub')
]
