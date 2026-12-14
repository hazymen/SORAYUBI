# SORAYUBI

ノートPCのインカメ1台で、壁面の電子黒板・プロジェクター投影・ホワイトボードなどを
「遠隔タッチパネル」のように指で操作するソフトウェアです。

## できること

- インカメ映像の中から操作したい平面（電子黒板・投影画面など）の四隅を手動で指定
- 指差しポーズの手(ポインティングハンド)で、平面表面上のカーソル位置を移動
- もう片方の手(コントロールハンド)の「パー → グー」の握り遷移でクリック
- グーを保持したまま指し位置を動かすとドラッグ
- 「操作開始」中は判定結果がPCのマウス操作として実際に反映される

## 導入方法（推奨）：最新リリース版

1. GitHub の [Releases](https://github.com/hazymen/SORAYUBI/releases) ページを開く
2. 最新リリースのzipファイル(`SORAYUBI.zip` など)をダウンロード
3. zipを好きな場所に展開し、フォルダ内の `SORAYUBI.exe` を起動
   ※ `_internal` フォルダは実行に必要なので、exeと一緒に移動・一緒に残しておく
4. 初回起動時に Windows の警告が出る場合があります（「詳細情報」→「実行」）

Python のインストールは不要です。

## 使い方

1. 起動後、設定ウィンドウのカメラ映像上で平面の四隅をクリックして判定範囲を設定
2. 指先で平面に触れる較正を行い、実スケールを確定
4. 「操作開始」でPC操作の反映をオンにする

## セットアップ(ソースから実行する場合)

```bash
pip install -r requirements.txt
python -m src.main
```

- Python 3.12 / OpenCV / MediaPipe を使用
- 設定は `config.yaml`(cm単位)で管理
- テスト: `pytest tests/`
- exeの再ビルド: `pyinstaller SORAYUBI.spec`

## 構成

```
src/          アプリ本体(main, ui, tracking, interaction)
tests/        pytest テスト
models/       MediaPipe ハンドランドマークモデル
dist/SORAYUBI/ ビルド済み実行ファイル
```
