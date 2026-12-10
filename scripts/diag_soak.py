"""ソークテスト: main.py を指定時間実行し、SORAYUBI ウィンドウのハング(IsHungAppWindow)を監視する.

ウィンドウはメインプロセス外にホストされる場合があるため、pid に依存せず
タイトル一致で監視する。SORAYUBI_DIAG=1 を子に渡すとループのハートビートが出力される.
"""
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DURATION_S = 240
POLL_S = 10

extra_args = sys.argv[1:]
child_out = open(ROOT / "soak_child_out.txt", "w", encoding="utf-8")
env = dict(os.environ)
env["SORAYUBI_DIAG"] = "1"
# -u で標準出力を無バッファ化し、kill時の出力喪失を防ぐ
proc = subprocess.Popen([str(ROOT / ".venv" / "Scripts" / "python.exe"), "-u", *extra_args], cwd=str(ROOT),
                        stdout=child_out, stderr=subprocess.STDOUT, env=env)
user32 = ctypes.windll.user32
EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

found_hung = False
found_window = False
t0 = time.time()
while time.time() - t0 < DURATION_S:
    time.sleep(POLL_S)
    if proc.poll() is not None:
        print(f"[{time.time()-t0:.0f}s] process exited rc={proc.returncode}", flush=True)
        break
    rows = []

    def cb(hwnd, lparam):
        buf = ctypes.create_unicode_buffer(256)
        if user32.GetWindowTextW(hwnd, buf, 256) > 0 and "SORAYUBI Settings" in buf.value:
            wpid = ctypes.c_uint()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
            rows.append((int(hwnd), wpid.value, bool(user32.IsWindowVisible(hwnd)), bool(user32.IsHungAppWindow(hwnd))))
        return True

    user32.EnumWindows(EnumWindowsProc(cb), None)
    if not rows:
        print(f"[{time.time()-t0:.0f}s] no window", flush=True)
        continue
    found_window = True
    for hwnd, wpid, visible, hung in rows:
        state = "HUNG!!" if hung else "ok"
        if hung:
            found_hung = True
        print(f"[{time.time()-t0:.0f}s] {state} hwnd={hwnd} pid={wpid} visible={visible}", flush=True)

print(f"RESULT: found_window={found_window} hung={found_hung}", flush=True)
if proc.poll() is None:
    proc.kill()
