# -*- mode: python ; coding: utf-8 -*-
"""SORAYUBI の PyInstaller ビルド定義 (one-folder).

ビルド: .\\.venv\\Scripts\\pyinstaller SORAYUBI.spec --noconfirm
成果物: dist/SORAYUBI/SORAYUBI.exe (モデル・config 同梱、較正ファイルは exe 横に保存)
"""
from PyInstaller.utils.hooks import collect_all

datas = [
    ("models/hand_landmarker.task", "models"),
    ("config.yaml", "."),
]
binaries = []
# mediapipe 用の PyInstaller フックが無いため依存データ・バイナリを丸ごと収集する
datas_m, binaries_m, hidden_m = collect_all("mediapipe")
datas += datas_m
binaries += binaries_m

a = Analysis(
    ["src/main.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_m,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SORAYUBI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SORAYUBI",
)
