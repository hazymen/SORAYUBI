# design.md — 仕様・要件詳細 (SORAYUBI)

本ドキュメントは本プロジェクトの仕様・要件の一次情報（Single Source of Truth）である。
経緯・研究計画・フェーズ管理は PLAN.md を参照。両者に矛盾が生じた場合は本ドキュメントを優先し、ユーザーに確認する。
（2026-12-09 時点の実装に基づく。実装変更時は本ドキュメントも更新する。）

## 1. システム概要

机上のノートPCのインカメで、前方の壁面にある平面（電子黒板/プロジェクター投影/ホワイトボード）を撮像し、
判定範囲（4隅手動指定）内のどこを指で指しているかを判定する。**両手方式**とし、
規定の指指しポージングの手を「ポインティングハンド」、もう片方を「コントロールハンド」とする。
ポインティングハンドはポインティングのみを行い、コントロールハンドは
パー(デフォルト)→グーへの握り遷移でクリックを判定し、クリック判定キープ中の
指し位置移動でドラッグを判定する。距離はカーソル表示ゲートとスケール較正の近接判定・
ドラッグ閾値の平面実寸換算のみに使用する。OSイベント注入は行わず可視化のみ。
実在平面に加え、空中に仮想的な平面を配置して同じ操作判定を行える仮想平面モードを持つ（§15）。

```
[インカメ映像] → ①4隅手動指定で平面領域設定 → ②クリック成立+近接で実スケール自動確定
              → ③両手検出(MediaPipe, num_hands=2) → ④役割割り当て(毎フレーム・ポーズ判定, §7.3)
              → ⑤ポインティングハンド: 指先3D位置・カーソル算出(§6) / コントロールハンド: パー/グー判定(§7.1)
              → ⑥クリック/ドラッグ判定(両手状態機械, §8) → ⑦可視化
```

## 2. 確定要件一覧

| 項目 | 決定内容 |
|---|---|
| 配置 | 机上ノートPCのインカメ → 壁面の平面 |
| 両手方式 | 両手同時判定を前提とする。カメラに両手が映っていることを前提に、規定の指指しポージングの手を「ポインティングハンド」、もう片方を「コントロールハンド」と定義 |
| 役割割り当て | 毎フレーム、指しポーズ確定の手をポインティングハンドと判定する（§7.3）。両手が同時に指しポーズの場合は役割判定不能（両方無効）として何もしない |
| ポインティングハンド | ポインティングのみを行う。指しポーズを維持している間、カーソル表示・操作が有効 |
| コントロールハンド | クリック判定のみを行う（副次的にドラッグ操作を担当、§8）。デフォルトポージングはパー、握ったグーでクリック |
| 距離① | 平面〜カメラ垂線距離（常時表示） |
| 距離② | 指〜カメラ距離（指先=landmark 8基準、ポインティングハンド基準、常時表示） |
| 距離③ | 指〜平面距離（ポインティングハンド基準、常時表示。カーソル表示ゲート・較近判定・ドラッグ閾値換算のみに使用） |
| カーソル算出 | カメラ原点から指先画素への光線と平面の交点（指し方向の延長上の表面位置） |
| カーソル有効条件 | 指〜平面距離 ≤ `cursor_enable_cm`（表示ゲートのみ。状態機械には関与しない） |
| クリック判定 | コントロールハンドがパー認識されたのち、ハンドトラッカーが途切れることなく（猶予 `control_lost_grace_frames` 以内）グーへ遷移した場合のみ成立。**グー確定時にポインティングハンドが映っていない場合はクリック不成立**（クリック位置が不明のため） |
| クリック判定キープ | グーが確定し続ける限りキープ。クリックと判定されなくなったら（非グー確定/前提喪失）キープは途切れる。キープ中はポインティングハンドの動き・一時不在に影響されない |
| ドラッグ | クリック判定キープ中の指し位置移動が平面実寸 `drag_start_cm` 以上になったらドラッグ判定・軌跡表示。解除（パー戻し等）まで DRAG 状態を維持 |
| 操作なし条件 | 両手とも検出なし／コントロールハンドのみ検出（クリック位置不明）／役割判定不能（両方指し・どちらも指しでない）の場合は何の操作も行わない。ポインティングハンド（指しポーズの手）のみ映っていればポインティングは行う |
| 領域指定 | 手動4隅クリックのみ（自動検出は行わない） |
| 平面実寸 | 指タッチ較正で映像から自動推定（実寸入力不要。実測距離入力も選択可） |
| カメラ内部パラメータ | FOV仮定（水平60°、カメラ別に設定）で開始 |
| 深度手がかり | 手の幅（人差し指MCP=landmark 5〜小指MCP=landmark 17）。ポインティングハンド基準 |
| 精度目標 | ±3cm程度（ヒステリシス・平滑化で吸収） |
| 設定管理 | cm単位、config.yaml |
| カメラ切替 | 複数カメラ対応・実行中切替（`c`キー）、カメラ別較正ファイル |
| 仮想平面モード | 空中に仮想平面を配置し実在平面と同じ操作判定（`v`キーで実在平面モードと切替、§15）。位置関係は「カメラ→仮想平面→手」で、手がカメラに近づくほど平面に近づく判定 |
| 仮想平面の配置 | カメラ光軸に垂直・カメラからの絶対距離で配置。サイズは常に指定距離でFOV一杯 |
| 仮想平面の距離設定 | config.yaml デフォルト + `Z`キー（ポインティングハンドの現在距離を平面距離に設定）+ 実行中キー調整（`↑/↓`、`+/-`）、独立JSONに自動保存、`R`でリセット。平面距離はモードごとに記憶され、モード切替でそのモードの設定値に自動復元 |
| 出力方法 | 可視化ウィンドウのみ（OSイベント注入は行わない） |

## 3. アーキテクチャ（モジュール構成）

```
kadai-kenkyu-xp1/
├── agent.md                      # 開発ルール（バイブコーディング規約）
├── design.md                     # 本ドキュメント（仕様の一次情報）
├── PLAN.md                       # 研究計画書（背景・フェーズ管理）
├── requirements.txt              # opencv-python, mediapipe, numpy, PyYAML, pytest
├── config.yaml                   # 全設定（§10）
├── calibration_camera{id}.json   # カメラ別較正結果（実行時生成、git管理対象）
├── models/hand_landmarker.task   # MediaPipe HandLandmarker モデル
├── scripts/verify_env.py         # 環境診断（9項目）
├── src/
│   ├── main.py                   # メインループ（§11）
│   ├── camera_manager.py         # カメラプロファイル・切替
│   ├── common.py                 # 設定読込・4点整列・物理サイズ計算
│   ├── calibration/
│   │   ├── manual_calib.py       # 手動4隅指定UI（cv2マウスコールバック）
│   │   ├── surface_calib.py      # 平面較正・仮想平面構築（§5, §15）
│   │   └── virtual_plane.py      # 仮想平面距離の状態保存・読込（§15）
│   ├── tracking/
│   │   ├── hand_tracker.py       # MediaPipe HandLandmarker(VIDEO)ラッパー(world landmarks含む)
│   │   ├── hand_roles.py         # 両手の役割割り当て・同一手追跡（§7.3）
│   │   ├── finger_3d.py          # 指先3D推定・3距離算出（§6）
│   │   ├── pose_gesture.py       # POINTING/OPEN/FIST/NEUTRALポーズ判定（§7.1）
│   │   └── press_gesture.py      # 【使用停止・温存】旧方式の押し込み検出（§7.2）
│   ├── interaction/
│   │   ├── smoother.py           # EMASmoother / ScalarEMA
│   │   └── interaction_detector.py # IDLE/ARMED/CLICK/DRAG状態機械（§8）
│   ├── ui/
│   │   ├── overlay.py            # カメラビュー重畳・サイドビュー（§9）
│   │   └── screen_view.py        # 平面ビュー（§9）
│   └── eval/accuracy_test.py     # グリッド点誘導精度評価→CSV（§12）
└── tests/                        # §12.2 参照
```

## 4. 共通規約

- **座標系**: 平面座標系は原点=4隅左上、X=第2隅方向、Y=第3隅方向。単位スケール時は1辺=1。
- **距離の符号**: `camera_to_plane` の返す平面距離はカメラ側（手前）を正とする。
- **単位**: 内部計算はメートル(m)。config.yaml は cm。
- **ランドマークID**: 指先=8、人差し指MCP=5、小指MCP=17、その他はMediaPipe標準。
- **Python**: 3.12.7（`.venv`）。実行は `.venv\Scripts\python.exe`。

## 5. 平面較正仕様（surface_calib.py）

### 5.1 ステップ1: 4隅手動指定（単位スケールPnP）

- `manual_calib.py` でフレーム上の4隅をクリック（TL, TR, BR, BL順）→ `order_points` で整列。
- 単位正方形 `[[0,0],[1,0],[1,1],[0,1]]` に対し `solvePnPGeneric`(SOLVEPNP_IPPE) で
  平面姿勢 rvec, tvec を**スケール不定**で復元 → `SurfaceCalibration(scale=0)`。
  正面平行に近い四角形では IPPE の2解の誤差がほぼ等しくなり OpenCV が傾いた反転解を
  返すことがあるため、誤差が近似している場合（2解目が1解目の1.05倍以内）は
  回転角が小さい（正面平行に近い）解を選択する（`_solve_unit_pose`）。
- この時点で平面法線・単位距離・単位ホモグラフィー `H_image_to_plane_unit` は利用可能。
- K（カメラ内部行列）はカメラプロファイルの `horizontal_fov_deg` から構築:
  `f = (width/2)/tan(fov/2)`。カメラ別・解像度別に生成する。

### 5.2 ステップ2: 実スケール確定（3方式、優先度順）

| 方式 | トリガ | 仕組み |
|---|---|---|
| (A) 自動指タッチ較正 | 実スケール未確定時にクリック判定成立（コントロールハンドのパー→グー遷移確定）かつ単位距離近接（`calibration_touch_proximity_unit`）が成立 | クリック成立瞬間のポインティングハンド指先画素の光線と単位平面の交点倍率 λ_unit と、手幅推定深度 z から `scale = z / λ_unit` を自動設定 |
| (B) 実測距離直接設定 | config `measured_surface_distance_cm` > 0（起動時に未確定なら適用） | `scale = measured_distance_m / plane_distance_unit` |
| (C) zキー再較正 | ユーザーが `z` キー押下（§11） | 次にポインティングハンドの推定が得られたフレームで方式(A)と同じ計算を実行 |

- 方式(A)(C)では同時に **タッチ時の手幅ピクセル `l_px_at_touch` を記録**し、
  `estimate_palm_width_at_touch` で手の実幅（palm_width_m）を推定・コンソールに提案表示する
  （「config.yaml hand.palm_width_cm に反映すると次回以降も保持」の案内）。
  推定値は **`palm_width_m_est` として較正ファイルに保存**され、次回起動時に
  config値より優先して使用される（FOV仮定の誤差が吸収され、絶対深度・仮想平面の精度が向上）。
- **異常スケール防止**: 較正結果の平面距離が `surface_min/max_cm` 範囲外の場合は
  スケールを較正前に戻して例外送出し、保存しない。
- 較正の近接判定は単位スケール距離閾値（`calibration_touch_proximity_unit`）を
  クリック成立瞬間の平滑化距離でスナップショット判定する。距離条件は仮でよい（ユーザー確認済み）。
  近接を満たさないクリックでは較正せず、再試行できる。
- スケール確定後の派生値: `t_real = scale×tvec`、`plane_distance_cam = scale×plane_distance_unit`、
  `plane_width_m = plane_height_m = scale`、実スケールホモグラフィー `H_image_to_plane`。

### 5.3 較正ファイル（calibration_camera{id}.json）

`SurfaceCalibration.to_dict()` の内容:
`K, rvec, tvec, scale, corners_image, l_px_at_touch, palm_width_m_est, plane_size_unit`。
`plane_size_unit` は単位スケール時の平面サイズ（既定 `(1,1)`=正方形。仮想平面は `(w/fx, h/fy)` の矩形、§15）。
`palm_width_m_est` は指タッチ較正で推定した手の実幅（m。0=未推定）。
旧形式ファイル（キー無し）は既定値として読み込む。
ファイル名は `calibration_path`（既定 calibration.json）の stem に `_camera{id}` を付加。
カメラ切替・4隅再指定・スケール較正のたびに保存され、起動時に自動読込。
**読込時の自動修復**: 読込したスケールの平面距離が `surface_min/max_cm` 範囲外の場合は
異常（例: 数十mの壁）とみなし、スケールを 0 にリセットして保存し直し、
指タッチ再較正を促す（`heal_loaded_calibration`）。

## 6. 指先3D推定・3距離仕様（finger_3d.py）

### 6.1 カーソル位置

- 指先画素 (u,v) を `K⁻¹` で光線逆投影し、`ray_to_plane`（光線∩平面）の交点を
  平面座標 (x,y) として採用。深度推定誤差の影響を受けない。
- `cursor_norm` = (x/plane_width_m, y/plane_height_m)。スケール未確定時は単位座標をそのまま使用。

### 6.2 距離推定（2モード）

**モード1: 絶対深度（スケール未確定時 / l_px_at_touch 未記録時 / 仮想平面モードでZキー較正前）**
```
z = focal × palm_width_m / l_px    (focal = (fx+fy)/2)
z は [depth_min_cm, depth_max_cm] にクランプ（手幅推定の暴発防止）
X_cam = z × (K⁻¹ [u,v,1]ᵀ)
distance_plane = camera_to_plane(X_cam) の符号付き距離
distance_camera = ‖X_cam‖
```

- **測定拒否**: 手幅 `l_px` が画像幅 × `min_width_ratio`（既定0.012）未満の場合
  （手が遠すぎる・エッジオンで潰れた・ランドマーク崩壊）は推定失敗（estimate が None を返す）。

**モード2: 比率ベース（スケール確定後・l_px_at_touch > 0）— 推奨動作**
```
touch_distance = touch_distance_m > 0 ? touch_distance_m : plane_distance_cam
distance_plane = plane_distance_cam − touch_distance × (l_px_at_touch / l_px)
```
palm_width/focal/FOV仮定の誤差に依存しない。`touch_distance_m` はタッチ較正が行われた時点の
平面距離で、物理的手がかり `focal×手幅 = タッチ時平面距離×l_px_at_touch` は不変のため、
タッチ後に平面距離を変更（仮想平面の `↑/↓` 調整等）しても深度推定が歪まない。
実在平面モードは `touch_distance_m = plane_distance_cam`（従来式と同一）。
距離から光線上の指先3D点を逆算:
`t_touch = plane_distance_cam / nv`、`t_hover = t_touch − distance_plane / nv`、`X_cam = t_hover × ray_dir`。
光線が平面に平行（|nv|≈0）な場合はモード1へフォールバック。

- 見かけの手幅 `l_px` が1px未満、またはlandmark 5/17 欠損時は推定失敗（estimate が None を返す）。

### 6.3 手幅フィルタ（smoothing.width_* 設定）

処理順:
1. **外れ値除去+追従制限**: 過去の中央値からの偏差を `width_outlier_ratio`
   （既定0.20）に制限した値を採用する。単一帧のグリッチは median フィルタが
   打ち消し出力にほぼ反映されず、持続的な手幅変化（手の前後移動）は毎帧最大
   ratio ずつ追従して約1秒以内に収束する。`0.0`で無効。
   （旧実装は偏差超過時に中央値をそのまま採用して履歴に戻していたため、急な
   手の移動後に中央値が更新されず深度・d_cam が永久に固定される不具合があった）
2. **平滑化**: `width_filter`
   - `"median"`（既定）: `width_window`（既定7）フレームの中央値
   - `"ema"`: `width_alpha`（既定0.3）の指数移動平均
   - `"none"`: 無効
3. フィルタ後の `l_px` で深度・比率を計算。estimation には生値 `l_px`
   （フィルタ前）とフィルタ後 `l_px_filtered` の両方を格納
   （Camera View では `hand_width_px=生値 (filt=フィルタ後)` と併記表示）。

## 7. ポーズ・役割判定仕様（pose_gesture.py / hand_roles.py）

### 7.1 ポーズ判定（pose_gesture.py）

- ポーズは1手につき1つの `PoseGestureDetector` インスタンスで判定する（§7.3）。
- 指ごとの直線性 ratio = `|TIP−MCP| / (|MCP−PIP|+|PIP−DIP|+|DIP−TIP|)`（画像ピクセル座標で計算）
- 直近 `pose_median_window`(3) フレームの各指ratioの**中央値**で判定する。
  ランドマークのジッタによる瞬間飛び(伸びた指が瞬間的に落ちる/曲がった指が瞬間的に膨らむ)で
  ポーズのデバウンスが積めない事象の対策。
- **親指はすべてのポーズ判定に含めない** — パーでは自然に開き、グーでは横に張り出すため
  画像直線性判定が不安定。親指が伸びていても曲がっていても各ポーズとして認識する。
- **POINTING（指しポーズ）**: 人差し指(5-6-7-8)・中指(9-10-11-12)の ratio ≥ `straightness_threshold`(0.85)
  かつ 薬指(13-16)・小指(17-20)の ratio ≤ `curl_threshold`(0.75)。
  旧方式の CLICK_POSE（人差し指+中指伸ばし）を流用した「規定の指指しポージング」であり、
  ポインティングハンドの識別に使用する（§7.3）
- **OPEN（パー）**: 4指すべての ratio ≥ `straightness_threshold`。コントロールハンドのデフォルトポージング
- **FIST（グー）**: 4指すべての ratio ≤ `curl_threshold`。クリック（§8）
- **NEUTRAL（中間）**: 上記いずれでもない。パー→グーの握り途中や半握り等。
  ランドマーク欠損時も NEUTRAL（欠損指を「曲がり」と誤判定しないよう、4指の必須
  ランドマークが全て揃わない場合は NEUTRAL + ratio履歴クリア）
- デバウンス: 生ポーズが現在の確定ポーズと異なるフレームを連続 `debounce_frames` 数えて
  確定ポーズを切り替える（途切れたらカウントリセット）。
- 距離比ベースのため手の向きに頑健。スケール不要。
- **既知の限界**: 遠距離(手が画像内で小さい)ではランドマークのジッタで直線性が悪化する。
  対策は指ratioのmedianフィルタ(本節)+閾値の余裕。実測値の取得には `debug: true` 時の
  コンソール診断出力 `POSEDBG`(秒1回、medianフィルタ後の直線性・ポーズ・状態)を使う。
  3D(world)座標系は指をカメラ奥方向へ指す姿勢で深度が観測できず歪むため、判定には使用しない。
- 判定生値(各指の直線性)は `debug: true` で Camera View に表示する（§9.1）。

### 7.2 押し込み検出（press_gesture.py）【使用停止・温存】

- **旧方式(単手)の人差し指関節屈曲角による押し込み検出は本要件から使用停止した。**
  モジュール・config(`press_*`)・テストは新旧比較実験に備えて温存しているが、
  メインの判定処理（§8）からは呼び出されない。
- 旧仕様の概要（参考）: world landmarks の人差し指関節屈曲角合計をEMA平滑化し、
  ヒステリシス（`press_on_deg` ON / `press_off_deg` OFF）+デバウンスで押し込みON/OFFを判定していた。

### 7.3 役割割り当て仕様（hand_roles.py）

- **役割の定義**: 毎フレーム、指しポーズ(POINTING)確定の手を「ポインティングハンド」、
  もう片方（検出されていれば）を「コントロールハンド」とする。
- **手の同一性追跡**: MediaPipe は手IDを返さないため、手首(landmark 0)位置の
  フレーム間最近傍一致で検出手を2つのスロットへ割り当てる（2手なら2通りの
  割り当てで総距離最小を採用）。各スロットが独立した `PoseGestureDetector` を持ち、
  検出順序がフレーム間で入れ替わってもポーズ状態を保持する。
- **役割の割り当て規則**:
  - 指しポーズ確定の手が1つ → それがポインティングハンド。もう片方をコントロールハンドに指定
  - 指しポーズ確定の手が2つ → **役割判定不能（両方無効）**。ポインティングなし・操作なし
  - 指しポーズ確定の手が0つ → ポインティングなし。**コントロールハンドの指定は保持**
    （指しポーズを一時崩した場合や、ポインティングハンドがフレームアウトした場合でも、
    コントロールハンドの状態機械は継続する）
  - 起動直後など指定履歴がなく指しポーズの手もない場合 → 役割未定義・操作なし
- **コントロールハンドの観測不能と途切れ猶予**: コントロールハンドの検出欠損・役割判定不能は
  連続 `control_lost_grace_frames`(既定3) フレームまでは「観測不能」とし状態を保持する
  （楽観ホールド）。猶予を超えると前提喪失(`control_lost`)として状態機械を IDLE へ
  リセットする。ポインティングハンドには猶予を適用しない（毎フレーム判定）。
- **コントロールハンドの同一性変化**(`control_reset`): 指定スロットが別の手に変わったフレーム
  （旧コントロールハンドが指しポーズになり役割が入れ替わった場合等）は状態機械を IDLE に戻す。
- **クリック成立の条件（§8の遷移と合わせ）**:
  1. コントロールハンドのパー認識（デバウンス確定）が済んでいること
  2. パー認識からグー確定まで、コントロールハンドのトラッキングが途切れていないこと（猶予内）
  3. 間にデバウンス確定した中間ポーズを挟まないこと（持続的な半握りは前提リセット、再パー認識が必要）
  4. グー確定フレームにポインティングハンドが映っていること
     （ポインティングハンド不在でグー確定した場合、クリックは不成立となり、
     再びパー認識からやり直す。コントロールハンドのみが映っている場合は
     クリック位置が不明のため何の操作も行わない）
- パー認識自体はコントロールハンド単独で成立する（ポインティングハンドの不在は
  クリック遷移の瞬間のみ判定に影響する）。

## 8. インタラクション状態機械仕様（interaction_detector.py）

状態: `IDLE / ARMED / CLICK / DRAG`

入力: `control_pose`(コントロールハンドのデバウンス済みポーズ。観測不能フレームは None),
`control_lost`(前提喪失。猶予超過の途切れ), `control_reset`(コントロールハンドの同一性変化),
`pointing_present`(ポインティングハンドの存在), `cursor_norm`(ポインティングハンドのカーソル)

```
IDLE   → ARMED : control_pose == OPEN（パー認識。ポインティングハンド不在でも成立）
ARMED  → CLICK : control_pose == FIST かつ グー確定フレームにポインティングハンドが存在
                 （click_norm に cursor_norm を記録 = ドラッグ移動量の基準点）
ARMED  → IDLE  : control_pose == NEUTRAL / POINTING（中間ポーズ確定・指しポーズ化で前提喪失）
CLICK  → DRAG  : クリック判定キープ中に指し位置移動 ≥ drag_start_cm（平面実寸）
CLICK  → ARMED : control_pose == OPEN（グー→パーの戻し＝マウスボタンを離す動作。再クリック可能）
CLICK  → IDLE  : control_pose == NEUTRAL / POINTING（非グー確定でキープ解除）
DRAG   → ARMED : control_pose == OPEN
DRAG   → IDLE  : control_pose == NEUTRAL / POINTING
control_lost  → 即座に IDLE
control_reset → 即座に IDLE（別手がコントロールハンドになったため積み直し）
control_pose is None（観測不能・猶予内）→ 状態保持（楽観ホールド）
```

- **距離非依存**: 状態機械はパー認識/グー遷移に距離を入力しない。
- **距離の役割**:
  - カーソル表示ゲートのみ（`is_cursor_enabled`、§2 カーソル有効条件）。
    ゲートはカーソル表示のON/OFFにのみ使用し、状態遷移には関与しない。
    ゲート判定はポインティングハンドの平滑化距離③を使用する。仮想平面モードでは
    far_side の符号反転をゲート内でのみ適用する（§15.4）。
  - ドラッグ開始判定: クリック判定キープ中の指し位置移動を平面実寸（`plane_size_m`）で
    換算し、`drag_start_cm` と比較する。閾値未満の移動でグーを離した場合はクリックとして扱う。
  - **スケール未確定(unit)モードでは平面実寸が不明のためドラッグ判定を無効化する**
    （`plane_size_m=None`。クリック判定自体は動作し、最初のクリックで自動較正が走る）。
- **厳密経路**: CLICK/DRAG には ARMED（パー認識）を経由してのみ入れる。IDLE で直接グーに
  なっても CLICK にならない。
- **クリック判定キープ**: FIST が確定し続ける限り CLICK/DRAG を維持する。キープ中は
  ポインティングハンドの動き・一時不在（`cursor_norm=None`）に影響されない
  （ポインティング不在中はドラッグ軌跡の追記のみ停止し、再検出で再開する）。
- **クリック不成立**: ARMED 中にグー確定したがポインティングハンド不在の場合は
  ARMED→IDLE（不成立）。再びパー認識からやり直す。
- ポーズは上流（§7.1）でデバウンス済みのため、状態遷移は即時。
- CLICK → ARMED への復帰で再度クリック可能（繰り返しクリック対応）。
- 状態機械自身はポーズ閾値を持たない（しきい値は gesture 設定に集約。ドラッグ閾値と
  猶予フレーム数のみコンストラクタ引数として受け取る）。

## 9. UI仕様

### 9.1 ウィンドウ（サイズは config `windows` で指定。Camera View は `cv2.WINDOW_NORMAL` でユーザーリサイズ可能、他は resizeWindow で固定）

| ウィンドウ | 既定サイズ | 内容 |
|---|---|---|
| Camera View | 1280×720 | 平面4隅枠（スケール未確定はオレンジ/確定は黄）、両手の骨格（役割ラベル POINT/CONTROL を手首付近に色分け表示）、指先マーカー、状態\|コントロールハンドポーズ(OPEN/FIST/NEUTRAL/NONE)、d_cam/d_plane(生)/d_plane(平滑化)/hand_width_px(生+フィルタ後) ※距離・手幅はポインティングハンド基準、Surface dist、FPS、較正ガイド（hint_text）。`debug: true` 時は各手のポーズ判定生値(idx/mid/rng/pnk の直線性)を追加表示 |
| Screen View | 640×360 | 平面矩形、カーソル（CLICK/DRAGで赤。CLICK成立時に1回だけ波紋、DRAG軌跡。カーソルは押し込み固定せずポインティングハンドに常時追従、ホバー時は影オフセット、ポインティング不在中は非表示）、状態・座標・コントロールハンドポーズ・FPS表示 |
| Side View | 480×270 | 平面に対する指の高さの側面図（max 15cm表示。ポインティングハンド基準） |

### 9.2 較正ガイド（hint_text、スケール未確定時のみ）

`Show both hands: POINT with one hand` → `OPEN palm with the other hand (control hand)` → `Near surface, make FIST with the control hand to calibrate`

## 10. 設定仕様（config.yaml 全項目）

```yaml
cameras:            # カメラプロファイル配列（id, name, width, height, fps, horizontal_fov_deg）
camera_index: 0     # 起動時に使用する cameras のインデックス
surface:
  manual_only: true # 4隅は手動指定のみ（自動検出なし）
distances:
  cursor_enable_cm: 20.0             # カーソル表示ゲート距離(指〜平面距離がこれ以内ならカーソル表示)
  calibration_touch_proximity_unit: 0.08 # 実スケール較正前のクリック較正有効近接: 単位スケール距離
  calibration_cursor_enable_unit: 0.20 # 実スケール較正前の仮カーソル表示ゲート: 単位スケール距離
  measured_surface_distance_cm: 0.0  # >0なら起動時に実測距離で直接スケール設定
  surface_min_cm: 20.0                # 平面〜カメラ距離の有効範囲
  surface_max_cm: 400.0
  depth_min_cm: 5.0                   # 絶対深度のクランプ下限
  depth_max_cm: 300.0                 # 絶対深度のクランプ上限
hand:
  num_hands: 2         # 同時検出する手の数（両手方式: 2固定）
  palm_width_cm: 8.5   # 手の実幅（優先。ポインティングハンド基準）
  palm_width_m: 0.085  # palm_width_cm 未指定時のフォールバック
  min_width_ratio: 0.012 # 手幅が画像幅のこれ未満なら深度推定を拒否
gesture:
  straightness_threshold: 0.85  # 指の伸び判定(画像座標・median後)。OPEN(4指)/POINTING(index+middle)に使用
  curl_threshold: 0.75          # 指の曲がり判定(画像座標・median後)。FIST(4指)/POINTING(ring+pinky)に使用
  debounce_frames: 3            # ポーズ確定デバウンス。パー→グー遷移中に中間ポーズが
                                # このフレーム数確定するとクリック不成立になる(§7.3)
  pose_median_window: 3         # 指ratioの短期medianフィルタ窓(ジッタ対策)
  control_lost_grace_frames: 3  # コントロールハンドのトラッキング途切れ猶予(§7.3)
  drag_start_cm: 2.5            # ドラッグ開始移動量閾値(平面実寸cm、§8)。
                                # スケール未確定時はドラッグ判定無効
  # --- 旧方式(単手: 押し込み/親指開きドラッグ)の設定。使用停止・温存(§7.2) ---
  thumb_open_ratio: 0.90        # 親指開き判定(旧DRAG_POSE)
  hold_straightness_threshold: 0.75 # 旧CLICK_POSE保持用の緩い中指伸び判定
  hold_curl_threshold: 0.85     # 旧CLICK_POSE保持用の緩い薬指・小指曲がり判定
  press_hold_angle_deg: 60.0    # 旧深押し込み保持の開始 index関節屈曲角(world)
  press_hold_middle_max_deg: 90.0 # 旧深押し込み保持の許容中指関節屈曲角(world)
  press_on_deg: 90.0            # 旧押し込みON角度(人差し指の関節屈曲角合計がこの角度以上)
  press_off_deg: 60.0           # 旧押し込みOFF角度(この角度以下へ戻す)
  press_debounce_frames: 3      # 旧押し込みONデバウンス
  press_release_debounce_frames: 5 # 旧押し込み解除デバウンス
  press_angle_alpha: 0.3        # 旧関節屈曲角合計のEMA平滑化係数
windows:              # camera / screen / side の width, height
smoothing:
  cursor_alpha: 0.4    # カーソルEMA
  height_alpha: 0.3    # 距離③EMA
  width_filter: "median"     # 手幅フィルタ none/ema/median
  width_window: 7            # median窓幅
  width_outlier_ratio: 0.20  # 外れ値除去閾値（0.0=無効）
  width_alpha: 0.3           # ema使用時の係数
virtual_plane:                     # 仮想平面モード（§15）
  distance_cm: 50                  # デフォルト距離（カメラからの絶対距離）
  min_cm: 20.0                     # Z/キー調整の下限
  max_cm: 200.0                    # Z/キー調整の上限
  step_cm: 5.0                     # キー1回あたりの変化量
  cursor_enable_cm: 13.0           # 平面の奥この距離以内でカーソル表示
  state_path: virtual_plane.json   # 調整済み距離・Z較正タッチ参照の自動保存先
calibration_path: calibration.json  # stemに_camera{id}が付加される
debug: false                        # trueでCamera Viewにポーズ判定生値を表示
eval:
  grid_rows: 8, grid_cols: 5, hold_seconds: 1.5, output_dir: eval_output
```

後方互換: `cameras` が無く旧形式 `camera`（単一辞書）がある場合はそれを1プロファイルとして読み込む。

## 11. main.py 動作仕様

### 11.1 起動シーケンス

1. config 読込 → カメラプロファイル → CameraManager 起動
2. カメラ別較正ファイルを読込（なければ4隅手動指定へ）
3. `measured_surface_distance_cm > 0` かつ未確定なら方式(B)でスケール設定
4. estimator / HandRoleTracker / interaction（スケール未確定時は unit_mode ゲート・ドラッグ判定無効）を生成
5. ウィンドウ3枚を生成・リサイズ

### 11.2 メインループ（毎フレーム）

撮像 → HandLandmarker検出（num_hands=2、landmarks + world landmarks）→
HandRoleTracker.update → 役割割り当て（§7.3）→
（ポインティングハンド検出時）estimator.estimate → cursor/distance EMA平滑化 →
interaction_detector.update(control_pose, control_lost, control_reset, pointing_present, cursor_norm) →
（スケール未確定かつクリック判定成立+近接なら自動較正 §5.2-A）→ 3ビュー描画 → キー処理。

- **ポインティングハンド基準**: 深度推定・距離②③・手幅・カーソルの算出は
  ポインティングハンドのlandmarksのみを入力とする。コントロールハンドは距離推定に使用しない。
- **ポインティングハンドの再検出時**: cursor/distance の EMA平滑化値を reset する
  （長時間不在後の再検出で古い位置へグライドするのを防止）。
- 自動較正（§5.2-A）: スケール未確定かつ `state==CLICK` の最初のフレームで1回だけ、
  クリック成立瞬間のポインティングハンド平滑化距離③（単位スケール）≤
  `calibration_touch_proximity_unit` を満たす場合に `_apply_touch_calibration` を実行。
  `l_px_at_touch`・`palm_width_m_est` はポインティングハンドの手幅・指先から記録する。
  近接を満たさないクリックは較正せず再試行可能。
- `z` 押下 → `pending_scale_calibration=True`。以降、ポインティングハンドの estimation が
  得られた最初のフレームで `_apply_touch_calibration`（スケール設定 + l_px_at_touch 記録 +
  palm_width 推定）を実行。仮想平面モード中は `pending_virtual_calibration=True` となり、
  最初の estimation フレームで `_apply_virtual_plane_touch`（§15.3）を実行する。
- 較正実行後は estimator（推定palm_width適用）・interaction（実寸引渡し更新）を再生成し、
  HandRoleTracker・各 smoother・estimator を reset。

### 11.3 キー操作

| キー | 動作 |
|---|---|
| `q` | 終了 |
| `c` | 次のカメラへ切替（較正ファイル・K・推定器も切替先用に再構築。仮想平面は新K・解像度で再構築。手幅pxのタッチ参照はカメラ依存のため無効化） |
| `m` | 4隅再指定（スケールは未確定に戻り、unit_mode のゲートで待機）。仮想平面モード中は無効 |
| `z` | 実在平面モード: スケール再較正（次のポインティングハンド検出フレームで実行）。仮想平面モード: 手の現在距離を仮想平面距離に設定（次のポインティングハンド検出フレームで実行、§15.3） |
| `v` | 実在平面モード⇔仮想平面モード切替（§15） |
| `↑`/`↓`（`+`/`-`） | 仮想平面距離を `virtual_plane.step_cm` ずつ増減（config の min/max でクランプ、`state_path` に自動保存） |
| `R` | 仮想平面距離を config のデフォルト値にリセット（自動保存も更新） |

## 12. 検証仕様

### 12.1 環境診断（scripts/verify_env.py）

9項目（Python/venv, numpy, PyYAML, OpenCV, MediaPipe, モデル, HandLandmarker推論,
幾何APIラウンドトリップ, Webカメラ）。コマンド:
`.\.venv\Scripts\python.exe scripts\verify_env.py`

### 12.2 単体テスト（tests/、全85件、カメラ不要の合成データで完結）

| ファイル | 範囲 |
|---|---|
| test_camera.py | プロファイル読込（新/旧形式）、カメラ切替、較正パス命名 |
| test_surface_calib.py | 単位PnP→スケール較正の合成ラウンドトリップ、image/camera_to_plane 往復、save/load、IPPE反転解の選択、palm_width_m_est 往復・旧形式読込 |
| test_virtual_plane.py | 仮想平面の幾何（距離・FOVサイズ・光線交点・符号付き距離）、絶対深度モードの距離③、比率ベース推定（touch_distance_m 参照）、距離状態・タッチ参照の保存/読込 |
| test_finger_3d.py | 深度推定・フィルタ・2モード距離推定・深度クランプ・測定拒否・持続変化への追従(デッドロック回帰)・単一外れ値抑制 |
| test_pose_gesture.py | POINTING/OPEN/FIST/NEUTRAL ポーズ判定・親指不問・medianフィルタ・デバウンス・ランドマーク欠損 |
| test_press_gesture.py | 【温存】旧方式の押し込みON/OFF・ヒステリシス帯維持・デバウンス・関節屈曲角算出・欠損フレーム・リセット |
| test_hand_roles.py | 役割割り当て（指しポーズの手=ポインティング）、両方指しの無効化、指しポーズ崩れ時のコントロール指定保持、途切れ猶予・前提喪失、検出順入れ替え時の同一手追跡、役割入れ替え時の control_reset |
| test_interaction.py | 両手方式の IDLE/ARMED/CLICK/DRAG 遷移、グー確定時のポインティング不在による不成立、クリック判定キープ・観測不能時の保持、中間ポーズによる前提喪失、ドラッグ開始閾値・unit モード無効化、far_side カーソルゲート |

実行: `.\.venv\Scripts\python.exe -m pytest tests`

### 12.3 精度評価（src/eval/accuracy_test.py）

グリッド点（既定8×5）を画面誘導し、各点を `hold_seconds` 保持中の
指し位置（正規化座標）・距離③・状態をサンプリング → CSV出力 + 誤差統計。

## 13. 制約・既知の限界・リスク対策

- 単眼深度推定の原理的限界（±2〜3cm）→ クリック/ドラッグ判定は距離非依存化（§8）したため、
  影響はカーソル表示ゲート（平滑化距離で判定）・較正近接判定（クリック成立瞬間の
  スナップショット＋再試行）・ドラッグ開始閾値（平面実寸換算）に限定。
  距離表示自体は比率ベース距離 + medianフィルタ + 外れ値除去で吸収
- FOV仮定の誤差は絶対深度に比例増幅 → スケール確定後は比率ベース推定で影響抑制、または実測距離直設定
- グー判定は画像ratioベースのため遠距離でジッタの影響を受けやすい →
  指ratioのmedianフィルタ + デバウンスで吸収。品質不足の場合は温存している
  world landmarks の関節角判定（§7.2）をグー検出のフォールバックへ転用可能
- ゆっくりグーへ握ると中間ポーズがデバウンス確定してクリック不成立になる →
  操作上はやや速く握る。必要に応じて `debounce_frames` を調整（§7.3）
- 両手同時検出（num_hands=2）による推論負荷の増加と遠距離での2手同時の精度低下 →
  高解像度運用。実測で不足する場合は信頼度閾値の調整を検討
- 手の交差・接近時は手首位置の最近傍一致が誤対応する恐れ（手の交差は非想定操作）→
  交差後は役割が再割り当てされ、コントロールハンド状態はリセットされる
- 手の向きによる見かけ手幅の変動 → 握り/指し両ポーズで安定な 5〜17 幅を採用
- 4隅が画面内に収まらないケース → 現状は対応外（PLAN.md課題）
- インカメ自動露出の乱れ → 手動露出設定項目は未実装（PLAN.md課題）
- 平面実寸は手幅推定に依存 → `palm_width_cm` を実測値に合わせることが精度の要

## 14. 拡張ポイント（未実装・PLAN.md参照）

- チェスボードによるカメラ内部パラメータ校正
- 4隅の一部が画面外でも指定可能なUI
- 手動露出/ホワイトバランス固定設定
- 肌色セグメンテーションによる代替指先検出（MediaPipe精度低下時のフォールバック）

## 15. 仮想平面モード仕様（build_virtual_plane_calibration / virtual_plane.py）

### 15.1 概要

実在平面（壁面）に触れられない・近くに平面がない環境でも、空中に仮想的な平面を配置して
実在平面と同じ操作判定（カーソル/クリック/ドラッグ）を行えるモード。
実在平面の4隅指定・タッチ較正に一切依存せず、距離指定だけで完結する。

**位置関係は「カメラ → 仮想平面 → 手」**。手は通常平面より奥（符号付き距離 h<0）にあり、
手がカメラに近づくほど平面に近づく判定となる。`Z` キーで手の現在距離を平面距離に
設定でき（実在平面モードの Z 較正と同じ UX）、距離はモードごとに記憶される。

### 15.2 平面の構築（build_virtual_plane_calibration）

- **配置**: カメラ光軸に垂直な平面を、カメラからの**絶対垂線距離** `distance_m` に配置。
- **サイズ**: 常に指定距離でFOV一杯。`plane_width = image_width×d/fx`、
  `plane_height = image_height×d/fy`。実在平面のサイズ・較正状態に依存しない。
- **構築方法**: 正面平行な矩形に対する `solvePnP(IPPE)` は正方形近似で反転解の曖昧性を
  生むため、**解析的に姿勢を構築**する:
  - `rvec = 0`（法線 = カメラ光軸方向 `(0,0,1)`、カメラ側を正とする符号規約は共通）
  - `tvec = (−cx/fx, −cy/fy, 1)`（単位距離1、平面座標原点=画像左上隅の光線との交点）
  - `plane_size_unit = (image_width/fx, image_height/fy)`、`scale = distance_m`
  - これにより `plane_distance_cam = distance_m`、4隅の光線は平面の4隅と一致する。
- **距離推定モード**: 構築直後は `l_px_at_touch = 0` のため `Finger3DEstimator` は
  モード1（絶対深度、手幅仮定）で距離③を算出する。
  `Z` キーによる仮想平面タッチ較正（§15.3）を実行すると
  `l_px_at_touch` / `touch_distance_m` が記録され、以後はモード2（比率ベース）に切り替わる。
- `SurfaceCalibration` に矩形平面を許す `plane_size_unit`（既定 `(1,1)`）を追加
  （§5.3）。実在平面の従来動作は変更なし。`image_to_plane` のホモグラフィーも
  矩形サイズを反映する。

### 15.3 モード切替と距離の設定

- **切替**: `v` キーで実在平面モード⇔仮想平面モードを切替。判定は常時どちらか一方。
  切替時は estimator に `set_calibration()` で平面を差し替え、interaction_detector を
  当該モードのしきい値で再生成し、平滑化・状態機械をリセットする。
- **距離の設定**:
  - デフォルトは config `virtual_plane.distance_cm`。
  - **`Z` キー**: 手の現在距離（深度推定値）をそのまま仮想平面距離に設定する
    （実在平面モードの指タッチ較正と同じ「次の手検出フレームで適用」方式）。
    同時にその瞬間の手幅ピクセルをタッチ参照
    （`touch_distance_m` = 設定距離, `l_px_at_touch` = 手幅px）として記録し、
    以後の距離推定を palm_width/focal 非依存の比率ベース（モード2）に切り替える。
    設定値は `virtual_plane.min_cm〜max_cm` にクランプ。
  - 実行中は `↑/↓`（`+`/`-` フォールバック）で `step_cm` ずつ増減。
    範囲は `min_cm〜max_cm` にクランプ。調整直後に `state_path` へ自動保存。
    タッチ参照は物理的手がかり（focal×手幅）として不変のため保持される。
  - `R` キーで config のデフォルト値にリセット（自動保存も更新）。
  - 起動時に `state_path`（既定 `virtual_plane.json`）があれば調整済み距離と
    タッチ参照を復元（距離は min/max にクランプ）。破損・不正値はデフォルトにフォールバック。
  - config.yaml は書き換えない（コメント・書式保護のため独立JSONに保存）。
- **平面距離のモード別記憶**:
  - 実在平面モードの記憶値 = 指タッチ較正で確定した平面距離（`calibration_camera{id}.json`）。
  - 仮想平面モードの記憶値 = `state_path` に保存された距離（Z 設定値 / `↑/↓` 調整値）。
  - モード切替（`v`）で estimator に当該モードの記憶値の平面が自動的に差し替わる。
  - カメラ切替（`c`）時は手幅ピクセルのタッチ参照が解像度・焦点距離依存のため無効化し、
    距離推定は絶対深度モードに戻す（再 `Z` で再較正）。
- **カメラ切替時**（`c` キー）: 新カメラの K・解像度で仮想平面を再構築。

### 15.4 クリック・ドラッグ判定とカーソル表示

- クリック・ドラッグ判定（§7の両手ポーズ判定 + §8の状態機械）は距離に非依存のため、
  実在平面モードと完全に同一のロジック・しきい値（`gesture.*`）で動作する。
  旧仕様の距離クリック帯（click_on/off_cm）と far_side 帯反転は廃止。
- ドラッグ開始閾値の平面実寸換算には構築した仮想平面サイズ（FOVから算出、常に実スケール）を
  使用するため、仮想平面モードでは常にドラッグ判定が有効。
- カーソル表示ゲートのみ距離を使用する: `virtual_plane.cursor_enable_cm` を
  「平面の奥側の距離」として解釈し、far_side の符号反転は `is_cursor_enabled` 内でのみ
  適用する（§8）。指しポーズ維持中の距離推定値の変動でも
  状態機械（ARMED/CLICK/DRAG）は影響を受けない。
- 仮想平面距離は min/max にクランプ済みのため、`surface_min/max_cm` による
  平面距離の有効範囲チェックは仮想モードでは行わない。

### 15.5 精度特性と制約

- 仮想平面タッチ較正（`Z` キー）実行後は距離③は比率ベース（モード2）となり、
  palm_width/focal/FOV仮定の誤差に依存しない（実在平面のタッチ較正と同等の精度特性）。
- `Z` キー較正前は距離③は手幅（`hand.palm_width_cm`）とFOV仮定に依存する絶対深度推定と
  なる。実在平面のタッチ較正が一度でも完了している場合、推定・保存された
  `palm_width_m_est`（§5.2, §5.3）を palm_width として使用するためFOV仮定の誤差が
  吸収される。未較正の場合は config 値の仮定に依存する。手幅を実測値に合わせることが
  精度の要（§13と同様）。
- 絶対深度は `[depth_min_cm, depth_max_cm]` にクランプされ、手幅が
  `min_width_ratio × 画像幅` 未満の帧は測定拒否となる（§6.2）。
  これにより手幅潰れ・ランドマーク崩壊時の異常距離表示（数十m等）を防ぐ。
  `Z` キーで設定する距離も同様に `virtual_plane.min_cm〜max_cm` にクランプされる。
- カーソル位置は深度に依存しない光線∩平面交点（§6.1）で、実在平面と同一の性質。
- 仮想平面モード中は実在平面向け操作（`m` 4隅再指定、スケール再較正、
  タッチによる自動較正）を無効化する。
- 可視化: Camera View に `Mode: VIRTUAL PLANE`・調整可能な距離表示、平面枠は
  画像全域のシアン矩形。Screen View の先頭に `VIRTUAL PLANE` を表示。
  Side View は距離③の断面表示を流用。
