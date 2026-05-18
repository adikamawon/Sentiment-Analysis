import subprocess
import sys
import os

os.chdir(r"c:\xampp\htdocs\nanda")

print("Starting Flask server...")
print(f"Working directory: {os.getcwd()}")
print(f"Python: {sys.executable}")

proc = subprocess.Popen(
    [sys.executable, "app.py"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1
)

print("Server started! PID:", proc.pid)
print("Waiting for output...")

import time
for i in range(10):
    time.sleep(1)
    line = proc.stdout.readline()
    if line:
        print(line.strip())
    if i >= 9:
        print("Stopping after 10 seconds...")
        proc.terminate()
        break
