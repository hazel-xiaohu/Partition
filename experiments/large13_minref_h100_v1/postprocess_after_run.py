#!/usr/bin/env python3
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
pid = int(os.environ['WATCH_PID'])
while Path(f'/proc/{pid}').exists():
    time.sleep(10)
subprocess.check_call([sys.executable, str(HERE / 'summarize.py')])
