import ctypes, sys
pid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
user32 = ctypes.windll.user32
EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
rows = []
def cb(hwnd, lparam):
    buf = ctypes.create_unicode_buffer(256)
    n = user32.GetWindowTextW(hwnd, buf, 256)
    wpid = ctypes.c_uint()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
    if 'SORAYUBI' in buf.value or (pid and wpid.value == pid and n > 0):
        rows.append((int(hwnd), buf.value, wpid.value, bool(user32.IsWindowVisible(hwnd)), bool(user32.IsHungAppWindow(hwnd))))
    return True
user32.EnumWindows(EnumWindowsProc(cb), None)
print('rows:', rows)
