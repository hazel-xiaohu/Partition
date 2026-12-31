#!/usr/bin/env python3
import os, subprocess, sys, time
from pathlib import Path

WATCH_PID=int(os.environ.get('WATCH_PID','0'))
HERE=Path(__file__).resolve().parent
if WATCH_PID:
    while Path(f'/proc/{WATCH_PID}').exists():time.sleep(10)
subprocess.check_call([sys.executable,str(HERE/'analyze_break_even.py')])
