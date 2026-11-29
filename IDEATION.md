# Question
Mujocoでシミュレーションしてロボティクスのセンサーデータと動画やアクチュエータのデータを取得することはできますか？
取得できるデータのバリエーションや量、環境設定等を教えてください。

# Answer
**はい、すべて取得できます。** MuJoCoでは物理状態・センサー値・アクチュエータの入出力を毎ステップ NumPy 配列として直接読み出せ、カメラ映像もオフスクリーンレンダリングでフレーム配列を取得して動画ファイルに書き出せます。

---

## 1. 取得できるデータのバリエーション

MuJoCoのランタイム状態は `mjData` 構造体に集約されており、物理ステップ（`mj_step`）のたびに更新されます。

### ① センサーデータ（`data.sensordata`）

MJCF（XMLモデル定義）の `<sensor>` 要素でロボットの任意部位（`site` / `body` / `joint` 等）に配置します。各センサーにはガウスノイズ（`noise`）や測定上限（`cutoff`）も設定できます。

| カテゴリ | 主なセンサー要素 | 取得できる内容 |
| --- | --- | --- |
| **慣性（IMU）** | `accelerometer`, `gyro`, `velocimeter`, `magnetometer` | 3軸加速度、角速度、並進速度、地磁気ベクトル |
| **力覚・触覚** | `force`, `torque`, `touch`, `touch_grid`（プラグイン） | 3軸力・トルク（6軸F/Tセンサー相当）、接触圧力、格子状の触覚画像データ |
| **関節・腱** | `jointpos`, `jointvel`, `jointlimitfrc`, `tendonpos`, `tendonvel` | 関節角度・角速度、可動域制限の反力、腱の長さ・速度 |
| **測距・空間** | `rangefinder`, `framepos`, `framequat`, `framelinvel`, `subtreecom` | レイキャスト距離（複数配置でLiDARを模擬）、絶対位置・姿勢（クォータニオン）、重心位置 |
| **アクチュエータ** | `actuatorpos`, `actuatorvel`, `actuatorfrc` | アクチュエータ側の変位・速度・発生力 |
| **その他** | `camprojection`, `clock`, `user` | モーションキャプチャ風の2D投影座標、シミュレーション時刻、ユーザー定義の任意値 |

### ② アクチュエータ・物理状態データ（`mjData` の直接参照）

センサーを明示的に定義しなくても、真値（Ground Truth）として以下の配列に常時アクセスできます。

* **指令・駆動系:** `data.ctrl`（制御入力）、`data.act`（空圧・油圧・筋モデル等の内部活性状態）、`data.actuator_force`（アクチュエータ出力）、`data.actuator_length` / `data.actuator_velocity`、`data.qfrc_actuator`（関節空間上の駆動トルク/力）
* **運動学・動力学:** `data.qpos`（関節位置・ベース姿勢）、`data.qvel`（速度）、`data.qacc`（加速度）、`data.qfrc_passive`（バネ・ダンパ・摩擦）、`data.qfrc_constraint`（拘束力）
* **接触詳細:** `data.contact`（接触点座標、法線ベクトル、めり込み量、接触対象ジオメトリID）および `mj_contactForce()` による接触力・摩擦力

### ③ カメラ映像・動画データ（`mujoco.Renderer`）

`<camera>` をワールド固定（俯瞰）やロボットのリンク（手先カメラ・頭部カメラ）に複数定義でき、以下の3種類の画像配列を取得できます。

* **RGB画像:** `uint8` 型の `(H, W, 3)` 配列
* **深度画像（Depth）:** `float32` 型の `(H, W)` 配列（`renderer.enable_depth_rendering()` を有効化）
* **セグメンテーションマスク:** 各ピクセルのオブジェクト種別・ID配列（`renderer.enable_segmentation_rendering()` を有効化）

動画化は、取得したRGBフレームのリストを `mediapy`、`imageio`、`OpenCV`、`FFmpeg` 等に渡して MP4/WebM にエンコードします。

---

## 2. 取得できるデータ量とスケーリングの目安

### サンプリングレートと容量

物理演算のデフォルト刻み幅は `timestep = 0.002` 秒（**500Hz**）ですが、用途に応じて 100Hz〜1000Hz 以上に変更可能です。通常、数値データは毎ステップまたは制御周期（50〜500Hz）で記録し、映像は **30fps / 60fps** に間引いてレンダリングします。

| データ種別 | 構成例 | 非圧縮サイズ目安 | 実用的な保存形式 |
| --- | --- | --- | --- |
| **状態・センサー・制御** | 計100次元 × `float64` × 500Hz | 約 **400 KB/秒**（約24 MB/分） | HDF5, Zarr, Parquet, LeRobot形式 |
| **単眼RGB動画** | 640×480 × 3ch × 30fps | 約 **27.6 MB/秒**（約1.6 GB/分） | H.264 / AV1 MP4（数MB/分まで圧縮） |
| **RGB + Depth（2視点）** | 640×480 × 2カメラ × 30fps | 約 **92 MB/秒** | RGBはMP4、Depthは16bit PNG/Zarr圧縮 |

### 生成スループットと大規模収集

* **CPU実行:** 物理計算のみであれば実時間の数倍〜数十倍速で動作します。C++の `mjBatch` や Python の並列ワーカーでマルチコア並列化が可能です。
* **GPU超並列（MJX / MuJoCo Warp）:** JAXベースの **MJX** や NVIDIA Warp ベースの **MuJoCo Warp** を用いると、同じ `mjModel` 構造のまま GPU 上で数千〜数万環境を並列シミュレーションでき、強化学習や大規模模倣学習向けに数百万〜数億ステップの軌道データを高速に生成できます。
* **ボトルネック:** 高解像度・マルチカメラのレンダリングは物理演算より圧倒的に重いため、映像付きデータセットを大量生成する場合は解像度を抑える（例: 224×224 や 320×240）か、レンダリング専用GPUワーカーを分離する構成が一般的です。

---

## 3. 環境設定と実装のポイント

### パッケージとモデル資産

* **本体:** `pip install mujoco`（DeepMind公式のネイティブPythonバインディング。旧 `mujoco-py` はメンテナンス終了のため非推奨）
* **動画・記録用:** `mediapy` または `imageio[ffmpeg]`、`h5py` / `zarr`
* **ロボットモデル:** 公式リポジトリの **MuJoCo Menagerie**（Franka FR3/Panda、UR5e、Unitree G1/Go2、ALOHA、Shadow Hand 等の調整済みMJCFモデル群）を流用するか、ROS用の URDF を読み込んでMJCFへ変換して使います。

### ヘッドレス環境（Linuxサーバー / Docker）の描画設定

GPUサーバーやコンテナ上で動画を生成する際、環境変数 `MUJOCO_GL` の設定が必須です。

| 実行環境 | `MUJOCO_GL` の値 | 備考 |
| --- | --- | --- |
| **Linux + GPU（推奨）** | `egl` | ディスプレイ不要で高速なGPUオフスクリーン描画 |
| **Linux + CPUのみ / CI** | `osmesa` | ソフトウェア描画（低速。`libosmesa6-dev` 等が必要） |
| **ローカルPC（画面あり）** | `glfw`（デフォルト） | Windows / macOS / X11環境での標準バックエンド |

### Pythonでの最小データ収集コード例

`mjData` の各フィールドは内部Cメモリへの直接参照（ビュー）であるため、**ログ保存時は必ず `.copy()` を呼ぶ**必要があります。`.copy()` を忘れると全ステップが最終フレームの値で上書きされます。

```python
import os

os.environ["MUJOCO_GL"] = "egl"  # GPUなし環境では "osmesa"

import mujoco
import numpy as np
import mediapy as media

model = mujoco.MjModel.from_xml_path("robot_scene.xml")
data = mujoco.MjData(model)

fps = 30
duration = 5.0  # 秒
frames = []
log = {"time": [], "qpos": [], "qvel": [], "ctrl": [], "act_frc": [], "sensor": []}

with mujoco.Renderer(model, height=480, width=640) as renderer:
    while data.time < duration:
        # 1. アクチュエータ指令を入力（例: ゼロ入力または方策出力）
        data.ctrl[:] = np.zeros(model.nu)

        # 2. 物理ステップ進行
        mujoco.mj_step(model, data)

        # 3. 数値データ記録（必ず .copy() で実体を複製）
        log["time"].append(data.time)
        log["qpos"].append(data.qpos.copy())
        log["qvel"].append(data.qvel.copy())
        log["ctrl"].append(data.ctrl.copy())
        log["act_frc"].append(data.actuator_force.copy())
        log["sensor"].append(data.sensordata.copy())

        # 4. 指定FPSに合わせてフレーム取得
        if len(frames) < data.time * fps:
            renderer.update_scene(data, camera="wrist_cam")
            frames.append(renderer.render().copy())

# 動画と数値ログの保存
media.write_video("rollout.mp4", frames, fps=fps)
np.savez_compressed("trajectory.npz", **{k: np.array(v) for k, v in log.items()})
```

---
# Question
Mujocoでロボティクスに関する多様な環境や動作のデータを収集し、その検索システムを作ることを目指します。検索はシーンや動作、センサー傾向の類似性や、時系列での挙動検索、自然言語からのシーン・動画検索等、レキシカル検索、ベクトル検索、全文検索、パラメータ検索をサポートします。また、各種要件でのランク学習もサポートします。
こうした合成データと検索システムを開発し実践するためのソフトウェア設計を熟考して提案せよ。

# Answer
本システムの核心的な設計課題は、**「500Hzの連続物理時系列」「30fpsのマルチ視点映像」「離散的なタスク・環境パラメータ」という時間粒度もモダリティも異なるデータを、同一の検索・ランキング基盤上で疎結合かつ高速に統合する点**にあります。

これを解決するため、「3階層の統一データ粒度」「物理真値（Ground Truth）を活用した自動アノテーション」「多段階ハイブリッド検索＋要件別LTR（Learning to Rank）」の3つを柱としたソフトウェア設計を提案します。

---

## 1. システム全体アーキテクチャ

データ生成・ストレージ・特徴抽出・検索・ランク学習の責務を6つの論理レイヤーに分離します。データレイク（Object Storage）を唯一の信頼できる情報源（Single Source of Truth）とし、検索インデックス群はすべて再構築可能な派生ビューとして扱います。

| レイヤー | 主な責務 | 推奨技術スタック例 |
| --- | --- | --- |
| **1. 合成データ生成層** | パラメータ空間探索、MJCF動的生成、物理ロールアウト、オフスクリーン描画 | MuJoCo, MJX / MuJoCo Warp, Ray（分散実行）, EGL |
| **2. ストレージ・カタログ層** | 高頻度時系列・動画・MJCFスナップショットの永続化、データセット版管理 | S3/GCS, Zarr / Parquet（時系列）, MP4（映像）, Iceberg / DuckDB（カタログ） |
| **3. 特徴抽出・アノテーション層** | 物理真値からのイベント抽出、VLM自動キャプション、時系列・視覚のベクトル化 | PyTorch, VLM（Qwen2.5-VL等）, SigLIP2 / InternVideo2, 時系列エンコーダ |
| **4. ハイブリッド検索エンジン層** | 全文・レキシカル、構造化フィルタ、マルチモーダルANN検索、イベント列検索 | **Vespa**（単一基盤で高度LTRまで完結）または **OpenSearch ＋ Qdrant/Milvus** |
| **5. クエリ解析・LTR層** | 自然言語からのフィルタ・重み抽出、マルチチャネル統合、要件別リランキング | LLM Query Router, LightGBM（LambdaMART）, DTWリランカー, Feast（特徴量ストア） |
| **6. 評価・フィードバック層** | 検索ログ収集、オフライン指標評価、教師データ生成、モデルの継続再学習 | MLflow / W&B, ClickHouse（検索ログ）, Airflow / Dagster |

---

## 2. 階層的データモデルとストレージ設計

ロボティクス検索では「摩擦係数が低い環境全体を探したい（エピソード単位）」と「把持直後に物体が滑った2秒間だけを探したい（区間単位）」が混在します。単一テーブルでは対応できないため、**3階層モデル**を採用します。

### 3つのデータ粒度

1. **Episode（エピソード層）:** 1回のシミュレーション試行。MJCFハッシュ、環境パラメータ（重力・摩擦・照明・物体配置）、ロボット機種、タスク定義、成否、総エネルギー、要約テキストを保持します。
2. **Segment / Window（セグメント層 — 検索の主単位）:** エピソードを **固定長スライディングウィンドウ**（例：2.0秒幅、0.5秒ストライド）および **動的イベント区間**（例：接近→接触→把持→持ち上げ）に分割した単位。視覚ベクトル、センサー波形ベクトル、イベント記号列、区間キャプションをインデックスします。
3. **Raw Stream（生データ層 — ストレージ直結）:** 500Hzの `qpos / qvel / ctrl / sensordata / contact` と30fpsのRGB/Depth映像。検索インデックスには直接載せず、`episode_id` と `[t_start, t_end]` でオブジェクトストレージから部分読み込み（Range Read）します。

### 物理データの保存フォーマット戦略

* **時系列（センサー・アクチュエータ・状態）:** **Zarr** または **Parquet**（チャンク単位で圧縮）。Zarrは多次元配列の時間スライス読み込みに強く、検索ヒット後に任意区間の波形だけを切り出してDTW照合や可視化を行う処理と極めて相性が良いです。
* **映像:** RGBはキーフレーム間隔（GOP）を短く設定した **H.264/AV1 MP4**（例：15〜30フレームごとにキーフレームを挿入し、任意タイムスタンプへの高速シークを担保）。DepthやSegmentationは16bit PNGまたはZarr圧縮。
* **完全再現性の担保:** 生成時に使用したMJCF XML本体、乱数シード、MuJoCoバージョン、制御方策のチェックポイントIDをエピソードメタデータに必須記録します。

### 検索インデックス用ドキュメント構造（Segment層 JSON例）

```json
{
  "segment_id": "ep_20261127_00482_seg_012",
  "episode_id": "ep_20261127_00482",
  "time_range": { "start_sec": 3.5, "end_sec": 5.5 },
  "hierarchy": { "task_type": "pick_and_place", "phase": "grasp_lift" },
  "params": {
    "robot_model": "franka_fr3",
    "object_mass_kg": 0.85,
    "surface_friction": 0.22,
    "ctrl_mode": "impedance",
    "task_success": false
  },
  "lexical_fields": {
    "auto_caption": "ロボットアームが金属円柱を把持して持ち上げる際、指先が滑り物体が傾いた。",
    "mjcf_entities": ["franka_hand", "steel_cylinder", "table_wood"],
    "event_sequence_tokens": "CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP GRASP_LOSS"
  },
  "sensor_stats": {
    "peak_contact_force_n": 42.8,
    "max_joint_torque_ratio": 0.91,
    "slip_velocity_mps": 0.14,
    "jerk_rms": 18.4
  },
  "vectors": {
    "text_emb": [0.012, -0.045, "..."],
    "video_emb_wrist": [0.104, 0.088, "..."],
    "video_emb_third_person": [-0.032, 0.071, "..."],
    "motion_sensor_emb": [0.221, -0.119, "..."]
  },
  "storage_uri": {
    "zarr_path": "s3://sim-lake/ep_00482/telemetry.zarr",
    "video_wrist": "s3://sim-lake/ep_00482/wrist.mp4"
  }
}

```

---

## 3. 多様な合成データ生成と自動アノテーション設計

### ① 網羅性と効率を両立する「2パス生成パイプライン」

高解像度・マルチカメラのレンダリングは物理計算より1〜2桁重いため、シミュレーション生成と映像レンダリングを分離します。

1. **Pass 1（物理ロールアウト＆フィルタリング）:** MJX / MuJoCo Warp または CPU並列ワーカーで、ドメインランダマイゼーション（質量、摩擦、照明、外乱、初期姿勢、制御ゲイン）を **準モンテカルロ法（Sobol列 / ラテン超方格サンプリング）** で網羅的に振って高速実行します。ここでは `qpos / qvel / ctrl / sensordata` のみ記録します。
2. **Pass 2（選択的レンダリング）:** Pass 1の物理ログから、重複する平凡な軌道を間引き、成功例・境界条件・失敗例（スリップ、衝突、トルク飽和）をバランスよく抽出した上で、EGLバックエンドのGPUワーカーで `mj_forward` による状態再生を行い、RGB/Depth/Segmentation映像を生成します。これによりストレージ容量とGPUコストを大幅に削減できます。

### ② MuJoCoの物理真値を活かした自動アノテーション

実機では人手ラベルが必要な事象を、MuJoCoの内部状態から決定論的に抽出します。

* **イベント検出器（Physics Event Extractor）:** `data.contact` の接触法線力・接線速度から「衝突」「スリップ」「離脱」を自動検出し、タイムスタンプ付きの離散イベント列（例：`APPROACH → CONTACT → SLIP → DROP`）を生成します。
* **統計サマリ抽出:** 各セグメントのアクチュエータ飽和率、消費電力（$\sum \vert{}\tau \cdot \dot{q}\vert{}$）、ジャーク（躍度）、エンドエフェクタ軌跡長を算出し、パラメータ検索用フィールドへ格納します。
* **VLMによる視覚キャプション生成:** 状態遷移が起きたキーフレーム群（例：セグメント内4〜8フレーム）と物理メタデータ（物体名・接触イベント）をVLMにプロンプト注入して説明文を生成します。物理事実をプロンプトに混ぜることで、VLM特有のハルシネーション（把持していないのに把持したと言う等）を抑止できます。

---

## 4. マルチモーダル＆時系列検索エンジンの設計

要求される全検索モードを、単一手法に無理に統合せず**役割分担された複数の検索プリミティブ**として実装します。

### 検索要件とインデックス手法のマッピング

| 検索要件 | インデックス手法 | 検索アルゴリズム・実装ポイント |
| --- | --- | --- |
| **パラメータ検索** | B-Tree / KD-Tree / Inverted Index | 数値範囲フィルタ（例：`friction 0.1〜0.3` かつ `peak_force 30N以上`）。前段フィルタ（Pre-filtering）としてANN検索と結合。 |
| **レキシカル・全文検索** | 転置インデックス（BM25 / BM25F） | 自動キャプション、MJCFエンティティ名、タスク記述を対象。フィールド別ブースト（タスク名 ＞ イベント語 ＞ 汎用キャプション）。日本語はSudachi/Kuromoji＋英語技術用語のカスタム辞書。 |
| **自然言語 → シーン・動画検索** | マルチモーダルDense Vector（HNSW）＋ BM25 | テキストクエリを **クロスモーダル空間**（SigLIP2 / InternVideo2等のText-Video共通空間）に射影し `video_emb` を検索。同時にテキスト埋め込みとBM25で `auto_caption` を引き、視覚と意味の両面をカバー。 |
| **シーン・動作の類似検索** | マルチベクトルHNSW | クエリ動画・シーンの `video_emb`（俯瞰＋手先）および `motion_sensor_emb` を用いた近傍探索。関節角度列はロボット機種間で次元が異なるため、**エンドエフェクタ6DoF軌道＋力覚の機種非依存空間**と**機種固有空間**の2系統を持つと汎用性が高い。 |
| **時系列での挙動検索** | **3層ハイブリッド（後述）** | 記号列検索 ＋ マルチスケール波形ベクトル ＋ DTW精密照合。 |

### 「時系列での挙動検索」に特化した3層ハイブリッド設計

時系列データは「時間軸の伸縮（速い動作と遅い動作）」「位相ズレ」「特定パターンの順序発生」があるため、通常のベクトル検索だけでは精度が出ません。以下の3層で解決します。

1. **記号化・イベント列による高速候補抽出（Symbolic / Lexical Recall）:**
* 物理イベント列（`CONTACT_START FORCE_SPIKE TANGENTIAL_SLIP`）および連続波形を離散記号化した **SAX（Symbolic Aggregate approXimation）** トークン列を転置インデックスに格納します。
* 「力覚スパイクの直後にスリップが起きた」といった順序・因果条件を、フレーズ近接検索（Slop付きフレーズクエリ）や正規表現検索でミリ秒オーダーで抽出できます。


2. **マルチスケール時系列ベクトル検索（Semantic Waveform Recall）:**
* 1秒・3秒・10秒など複数スケールのウィンドウに対し、時系列基盤モデル（Chronos, MOMENT等）またはドメイン特化の自己教師ありエンコーダ（Contrastive Learningで学習した1D-CNN / Transformer）で固定長ベクトルを生成し、HNSWで「全体的な傾向が似た波形」を引きます。


3. **上位候補に対する厳密波形照合（Exact Subsequence Reranking）:**
* 1と2で絞られた上位候補（例：200〜500セグメント）に対し、Zarrから該当区間のダウンサンプリング波形を取得し、**Subsequence DTW（動的時間伸縮法）** や **正規化相互相関** を計算してスコア化します。このスコアを後段のランク学習（LTR）の特徴量として渡します。



### 検索エンジン基盤の選定指針

* **構成A：Vespa 一本化（最も推奨）**
* BM25、構造化フィルタ、複数HNSWベクトル、テンソル演算、さらに **ONNX/LightGBMによる多段階ランク学習（First-phase / Second-phase / Global-phase）をエンジン内部でネイティブ実行** できます。ネットワークホップとデータ二重管理を最小化でき、複雑なマルチモーダルLTR要件に最も適合します。


* **構成B：OpenSearch ＋ 専用Vector DB（Qdrant / Milvus）＋ Pythonリランカー**
* 既存のクラウドマネージド基盤やエコシステムを活かしたい場合に有効。OpenSearchで全文・パラメータ・イベント列を担い、Vector DBで多視点・時系列ベクトルを担い、アプリケーション層（FastAPI / Ray Serve）で統合・DTW・LTRを実行します。



---

## 5. 多段階リトリーバルと要件別ランク学習（LTR）設計

検索の目的（ユースケース）によって「良い検索結果」の定義は真逆になります。たとえば「模倣学習の訓練データ収集」では多様性と成功率が重視されますが、「制御器のデバッグ」では失敗・異常の再現性と波形一致度が最優先されます。

### 検索パイプラインの5ステップ

1. **Query Understanding & Routing（クエリ解析）:**
* クエリ入力（自然言語、サンプル動画、サンプル波形、JSON条件）を受け取り、軽量LLMまたはルールベースで **「ハードフィルタ条件」「ソフトブースト条件」「検索プロファイル（用途）」** に分解します。
* 例：「滑りやすい床で重い箱を落としたシーン」→ `filter: {friction < 0.35, task_success: false}`, `lexical: "箱 落とす"`, `event: "SLIP DROP"`, `profile: "failure_analysis"`。


2. **Multi-Channel Recall（並列候補抽出）:**
* BM25、イベント列検索、Text-to-Video ANN、Sensor/Motion ANN の各チャネルを並列実行し、それぞれ上位 $K$ 件（例：各200件）を取得します。


3. **Candidate Merge & Coarse Ranking（粗統合）:**
* **RRF（Reciprocal Rank Fusion）** またはプロファイル別の線形重み付けで重複排除・統合し、上位300〜500件に絞ります。


4. **Feature Hydration & Context-Aware LTR（特徴量補完＋要件別ランク学習）:**
* 候補300件に対し、オンデマンド計算特徴（DTW距離、クロスエンコーダ類似度、パラメータ近接度）と事前計算特徴（データ品質スコア、異常度）を結合し、**要件プロファイル別のLTRモデル** でスコアリングします。


5. **Post-Processing（多様性制御・時間重複排除）:**
* 同一エピソードの隣接ウィンドウ（例：3.5〜5.5秒と4.0〜6.0秒）ばかりが上位を独占するのを防ぐため、**時間IoUによるNMS（Non-Maximum Suppression）** と、環境多様性を保つ **MMR（Maximal Marginal Relevance）** を適用します。



### LTRモデルの設計詳細

#### 特徴量カテゴリ（Feature Groups）

* **モダリティ一致特徴（Query-Item）:** BM25スコア（フィールド別）、Text-Video Cosine、Video-Video Cosine、Sensor Vector Cosine、Subsequence DTW距離、イベント列編集距離（Levenshtein距離）。
* **物理パラメータ近接特徴:** 質量差、摩擦係数差、ロボット機種一致フラグ、制御方式一致フラグ。
* **アイテム固有の品質・価値特徴（Item-Static）:** 物理演算の数値安定性（貫通・発散の有無）、センサーS/N比、エピソード内の情報量（状態分散・エントロピー）、異常スコア。
* **クロスモダリティ整合特徴:** 「テキスト類似度は高いがセンサー類似度が低い」といったモダリティ間の乖離度。

#### 要件別モデルの切り替え戦略

単一のLTRモデルに全要件を混ぜると勾配が競合して精度が落ちます。以下の2通りのいずれかを採用します。

* **プロファイル別専門モデル（初期〜中期に推奨）:** 用途ごと（例：`scene_discovery` / `sensor_anomaly_debug` / `training_data_mining` / `sim_config_match`）に独立した **LightGBM（`lambdarank` / `rank_xendcg`）** モデルを学習・配備します。特徴量パイプラインは共通化し、推論時のモデルIDのみ切り替えます。
* **条件付きニューラルLTR（成熟期）:** 検索プロファイルIDやユーザーの重みスライダー値をコンテキスト埋め込みとして入力する Multi-Task / Context-Aware Reranker を構築します。

#### 教師データ（Relevance Labels）のハイブリッド構築

初期はクリックログが存在しないため、**合成データの強みを使った3段階の教師データ生成**でコールドスタートを突破します。

1. **物理真値による自動擬似ラベル（Silver Label）:** 「既知の軌道 $A$ と同じ物理現象・同じパラメータ近傍・DTW距離が小さい軌道 $B$ は適合度が高い（Grade 3〜4）」というルールで、人手ゼロで数十万件のランキング学習ペアを生成します。
2. **VLM / LLM-as-a-Judge によるクロスモーダル評価:** 自然言語クエリと候補動画・物理ログを高性能なマルチモーダルLLMに提示し、5段階（0〜4）の適合度と理由を採点させて蒸留用データセットを作成します。
3. **Human-in-the-Loop / 暗黙フィードバック（Gold Label）:** 検索UI上でエンジニアが「再生した区間」「学習データセットへ採用（Export）したエピソード」「デバッグ用にブックマークしたログ」をインプレッションログと紐付け、Position Biasを補正（Inverse Propensity Weighting）した上で継続的にLTRモデルを再学習します。

---

## 6. 段階的実装ロードマップと設計上の落とし穴

最初からフルスタックを組むと検証サイクルが重くなるため、3フェーズでの立ち上げを推奨します。

### 実装フェーズ

1. **Phase 1：最小データ基盤とハイブリッド検索MVP**
* MuJoCo Menagerieの数モデルで2パス生成パイプラインを構築し、Zarr＋MP4＋Parquet形式で数千エピソードを蓄積。
* 物理イベント自動抽出＋VLMキャプション＋SigLIP2（視覚）＋簡易統計量ベクトルをインデックス化。
* RRFベースのハイブリッド検索と時間NMSによる重複排除までを稼働させる。


2. **Phase 2：時系列挙動検索の深化と自動LTR導入**
* SAXトークン化および時系列エンコーダを導入し、リランク段にSubsequence DTWを組み込む。
* 物理真値＋LLM-as-a-Judgeによる擬似教師データで、プロファイル別のLightGBM（LambdaMART）モデルを学習・組み込み、NDCG@10 / MRRでRRFベースラインと比較検証する。


3. **Phase 3：MJX大規模生成とオンライン学習ループ**
* MJX / MuJoCo Warpで数十万エピソード規模へ拡張。
* 検索UIでの採用・再生・エクスポートログを自動収集し、特徴量ストアとLTRモデルの定期再学習・A/Bテスト基盤を回す。



### 実践時に陥りやすいアンチパターンと対策

* **ウィンドウ重複による検索結果の汚染:** スライディングウィンドウをそのまま返すと、Top-10すべてが同じエピソードの0.5秒ズレた区間になります。時間軸NMS（同一エピソード内で重複する区間は最高スコアのみ残す）は初期段階から必須です。
* **動画と高頻度センサーの時間同期ズレ:** 物理500Hzと映像30fpsでタイムスタンプの丸め誤差が蓄積すると、検索でヒットした動画と波形グラフがズレます。必ず `data.time`（シミュレーション絶対時刻）を共通キーとし、フレーム番号ではなく秒単位のメタデータで紐づけてください。
* **学習時と推論時の特徴量乖離（Training-Serving Skew）:** LTRモデル学習時にオフラインで計算したDTWや正規化スコアの定義がオンライン検索時と微妙に異なると、ランキングが崩壊します。検索リクエスト時に実際に計算された全特徴量ベクトルをそのままログ保存（Feature Logging）し、そのログを直接LTRの学習入力に使う設計にしてください。
* **ロボット機種間の状態空間の非互換:** 7軸アームと四足歩行ロボットでは `qpos` の次元も意味も異なります。時系列検索を機種横断で行いたい場合は、生関節ベクトルだけでなく「エンドエフェクタ軌跡・重心速度・総接触力・正規化トルク負荷率」といった機種非依存の共通物理表現（Canonical Representation）を別途定義してインデックス化してください。
