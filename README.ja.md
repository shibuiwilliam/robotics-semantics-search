# RoboSearch

[English](README.md) | 日本語

**ロボットのシミュレーションデータを意味で検索するシステムです。** RoboSearch は MuJoCo でロボットの物体操作エピソードを生成し、物理シミュレーションの結果から自動でラベルを付けます。そのデータを、自然言語、物理条件、イベントの順序、波形の形で検索できます。検索結果の並び順は、制御器のデバッグ、学習データの選別、同じシミュレーション設定の探索といったユースケースごとに変わります。

MacBook（Apple Silicon）で動きます。GPU、Docker、API キーは不要です。

![Web UI で日本語のイベントクエリを検索した結果](blog/ja.imgs/ui-search-ja-event.png)

*「力覚スパイク直後に滑った」の検索結果です。ルーターが `sensor_anomaly_debug` プロファイルと、イベント条件 `FORCE_SPIKE_Z then TANGENTIAL_SLIP` を選んでいます。*

## 何を検索できるか

| 問い合わせ | RoboSearch が使うもの |
| :--- | :--- |
| 「UR5eが円柱を落とす」 | パラメータの絞り込み（ロボット、物体形状、結果）と、テキスト・動画の埋め込み |
| 「力覚スパイク直後に滑った」 | 物理イベントの順序（`FORCE_SPIKE_Z` の後に `TANGENTIAL_SLIP`） |
| 「棚への配置の失敗」をプリセット `qa_failure_triage` で | ユースケースのプリセット（プロファイル、絞り込み、エピソードごとの件数上限） |
| このセグメントに似た動きを、別のロボットで | バリエーションファミリーを使った keep/vary 検索 |
| この力の波形 | 3段階の時系列検索（記号トークン、波形ベクトル、厳密な Subsequence DTW） |

クエリは日本語でも英語でも書けます。

## 仕組み

1. **生成:** MuJoCo で Franka Panda と UR5e のスクリプト制御による物体操作をシミュレーションします。物体、材質、摩擦、制御器、外乱はランダムに変えます。テレメトリは 500 Hz で記録し、一部のエピソードは手首カメラと三人称カメラでレンダリングします（RGB、深度、セグメンテーション）。
2. **アノテーション:** 物理イベント（接触、すべり、落下、力のスパイクなど）、フェーズ、波形トークン、日英のキャプションを、シミュレータの正解値から導出します。人手のラベル付けはありません。
3. **索引:** セグメントごとに、テキスト・動画・動きの埋め込みと、全文検索用・絞り込み用のフィールドを作ります。
4. **検索と順位付け:** 絞り込み、全文検索、ベクトル検索、時系列マッチングの結果を統合し、ユースケースごとに並べ替えます（LightGBM による Learning to Rank）。

![RoboSearch の6つのレイヤー](blog/en.imgs/diagram-layers.png)

## クイックスタート

必要なもの: Apple Silicon の macOS、[Homebrew](https://brew.sh)、[uv](https://docs.astral.sh/uv/)。

```bash
git clone --recursive https://github.com/shibuiwilliam/robotics-semantics-search.git
cd robotics-semantics-search
brew install libomp ffmpeg
uv sync --extra ml-local
```

小さなコーパス（200エピソード、約1分）を作り、索引を作って検索します。

```bash
uv run robosearch corpus build bench-small
uv run robosearch annotate --run-id bench-small
uv run robosearch index --run-id bench-small --index-name bench-small
uv run robosearch search "グリッパーがテーブルに衝突" --index-name bench-small
uv run robosearch serve --index-name bench-small     # Web UI: http://127.0.0.1:8000/ui/
```

最初の `index` の実行で、2つの埋め込みモデルを Hugging Face からダウンロードします。生成したデータは `./data` に置かれます（`--data-dir` または `ROBOSEARCH_DATA_DIR` で変更できます）。

コマンドの一覧は `uv run robosearch --help`、各コマンドのオプションは `uv run robosearch <command> --help` で確認できます。

## 検索のオプション

```bash
# 順位付けのプロファイルを選ぶ
uv run robosearch search "把持中の振動" --index-name bench-small --profile sensor_anomaly_debug

# ユースケースのプリセットを使い、1エピソードから1件だけ表示する
uv run robosearch search "棚への配置の失敗" --index-name <index> --usecase qa_failure_triage --max-per-episode 1

# あるセグメントに似たものを、ロボットとタスクは同じまま、物体を変えて探す
uv run robosearch similar "<segment_id>" --index-name <index> --keep robot_model,task_type --vary object
```

**順位付けのプロファイル**

| プロファイル | 用途 |
| :--- | :--- |
| `scene_discovery` | テキストや動画でシーンや失敗の様子を探す |
| `sensor_anomaly_debug` | 力のスパイク、振動、すべり、不安定な挙動を探す |
| `training_data_mining` | 模倣学習向けに、きれいで多様な成功エピソードを集める |
| `sim_config_match` | 物理パラメータが同じ、または近いエピソードを探す |

**ユースケースのプリセット:** `qa_failure_triage`、`controller_debug`、`dataset_curation`、`sim_to_real_match`、`scene_browse`、`device_recall`。プリセットは `bench-diverse-tiny` のようなシナリオ付きコーパスで使います。詳しくは [docs/phase6-scenarios.md](docs/phase6-scenarios.md) を見てください。

Web UI では、該当する区間の動画の再生、結果のテレメトリ表示、検索結果のエクスポート（Parquet、HDF5、LeRobot v3.0 形式）ができます。

![テレメトリビューア](blog/ja.imgs/ui-telemetry-viewer.png)

## データセット

生成したコーパスを Hugging Face で公開しています: [cvusk/robotics-semantic-search](https://huggingface.co/datasets/cvusk/robotics-semantic-search)（CC BY 4.0）。

- 6つのコーパス: `bench-small`、`bench-medium`、`bench-gate`、`bench-gate2`、`bench-diverse`、`video-500`。
- 10,100エピソード（うちレンダリング済み1,460）、合計約35 GB。
- エピソードのカタログと218,324セグメントの Parquet。セグメントには日英キャプション、物理イベント、SAX トークン、埋め込みベクトルが付いています。
- エピソードごとの zip に入った生データ: Zarr のテレメトリ、MP4 動画、深度とセグメンテーション、MJCF スナップショット、正解値。

```python
from datasets import load_dataset

segments = load_dataset("cvusk/robotics-semantic-search", "segments", split="train")
```

MJCF スナップショットに含まれる MuJoCo Menagerie のロボットモデルは、それぞれ元のライセンス（Apache-2.0、BSD-3-Clause、BSD-2-Clause）に従います。ライセンス文はデータセットに同梱しています。どのコーパスも、このリポジトリの設定から再生成できます。

## 現状

概念実証（PoC）です。開発フェーズ（0〜6）はすべて完了しています。

- **フェーズ0〜2:** データ生成、アノテーション、ハイブリッド検索。
- **フェーズ3:** 時系列の再ランキングと Learning to Rank。
- **フェーズ4:** フィードバックループ。
- **フェーズ5:** 任意のスケールアウト（Vespa、S3、ClickHouse、Dagster、MJX）。範囲を縮小して完了しました。Vespa での配信は接続しておらず、MJX は GPU で実行したことがありません。
- **フェーズ6:** シナリオの多様化とユースケース検索。

`sensor_anomaly_debug` プロファイルは学習済みモデルで順位付けし、ほかの3つのプロファイルは順位統合（RRF）を使います。計測値は [docs/benchmarks.md](docs/benchmarks.md) にあります。

## さらに詳しく

- [DEVELOPMENT.md](DEVELOPMENT.md): 開発者向けガイド（英語）。セットアップ、テスト、アーキテクチャ、開発の進め方、ドキュメントの一覧。
- [docs/phase6-scenarios.md](docs/phase6-scenarios.md): シナリオ、ユースケースのプリセット、バリエーション検索。
- [docs/phase3-ltr.md](docs/phase3-ltr.md) と [docs/phase4-feedback.md](docs/phase4-feedback.md): 順位付け、API、Web UI。
- [blog/blog.ja.md](blog/blog.ja.md): 設計、結果、開発の進め方を解説した記事。英語版は [blog/blog.en.md](blog/blog.en.md)。

## ライセンス

コードは Apache License 2.0（[LICENSE](LICENSE)）です。データセットは CC BY 4.0 です。MuJoCo Menagerie のモデル（`third_party/` の git サブモジュール）は、それぞれ元のライセンスに従います。
