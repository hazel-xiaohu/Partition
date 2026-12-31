#!/usr/bin/env python3
import subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
for script in ('prepare.py','run.py'):
 rc=subprocess.call([sys.executable,str(HERE/script)])
 if rc:raise SystemExit(rc)
