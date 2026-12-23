# Phase 7 技術レポート: Gemini Robotics ER 2 を「較正された測定器」として使う

作成日: 2026-12-23。対象読者: プロジェクトオーナー。第1部と第2部は別々の書き手が出典ファイルから書き起こしました。数値の出典は表ごとに明記しています。出典に無い値は「不明」としています。

## 全体の要約(オーケストレーターによる整理)

- **何をしたか:** ER を、物理の正解値が存在する場面(ER-Sim-Bench)で較正し、正解が存在しない場面(判定、注釈の第二意見、画像・動画クエリ、キャプション、エージェント)でだけ使う方針で、段階的に検証しました。ER は API 専用で、検索の提供経路には入れていません。
- **較正の結果(第1部):** 指差し(`point_named`)の命中率は 0.895 [0.845, 0.930] と強い一方、成否判定、進捗、失敗時刻は定数予測と大差ないか、下回ります。そのため信頼ポリシー(D-086)は 412 セル中 400 が `audit_only`、`soft_boost` 9、`pseudo_label` 3、`hard_filter` 0 で、権限が付いたのは `point_named` と `point_all` だけです。
- **注釈監査(第1部):** 一覧にした 192 件のうち、確認された注釈欠陥は 13 件(0.068 [0.040, 0.112])です。多くは検出器の欠陥ではなく、ラベル方針と ER 側の誤りでした。
- **判定、メディア、キャプション(第2部):** visual-v1 パイロットでは go 基準(下限 0.65 超)を満たしませんでした。メディア解析は `outcome` が全件 `unknown` で、ハードフィルタは到達不能です。キャプションの overlay 比較(K2)は、ローカルの Coder 判定がほぼ定数(grade 3 が 87.4 %)のため、**inconclusive** です。
- **エージェント実験(第2部):** E5b は承認済みですが、**あなたの判断で見送り、未実行**です(D-101)。E5c(計画段階)は 2026-12-23 に実行し、400 スロット、800 呼び出し全件成功、承認 286 件、費用 $4.2565 でした。`bench-erplan` コーパスは未構築です。
- **費用と状態:** 課金累計は $116.94(上限 $150、残り $33.06)。Phase 7 は 72 行中 66 行が完了、P7-E5 が進行中で、E6、EV、DOC、RPT とゲート G7 は未了です。
- **このレポートで言えないこと:** ER の視覚品質は測定されていません。実機映像での ER の性能も、このリポジトリには測定がありません(render-to-real gap)。

出典ファイル間の食い違い(キャプション対象数の 2,891 と 2,902、ledger の usage 合計と charged 合計の差など)は、各部の本文に注記しています。

---

# 第1部: ER-Sim-Bench による較正と注釈監査

作成: doc-writer、2026-12-23。対象読者: プロジェクトオーナー。言語: 日本語(識別子、ファイル名、指標名は英語のまま)。

この文書は Phase 7(Gemini Robotics ER 2、以下 ER を「較正された測定器」として使う試み)のレポートの第 1 部です。範囲は次の 3 つです。

1. ER の物理正解値(ground truth)と ER-Sim-Bench の基本 run(設計、層、能力、採点、結果、ローカル baseline、較正、受理された信頼ポリシー `P7-A9`/D-086)。
2. 注釈監査(ER を物理注釈の「セカンドオピニオン」として使う試み): 方法、トリアージ、問題の分類、割合、バックログ B-85 から B-91 の発見。
3. ER の強み・失敗モードと、描画(MuJoCo)から実機映像への移行ギャップ(render-to-real gap)について分かったこと。

読み方の約束です。**「測定」と書いた数値はすべて出典ファイルから転記したものです。**「解釈」と書いた文は、出典の評価者(evaluator)や設計者(architect)の解釈を転記したものです。doc-writer が出典の事実を要約して整理した箇所は「整理」または「要約」と明記し、いずれも確定した結論ではありません。出典に数値がない箇所は `(不明: 出典に記載なし)` と書きます。この文書は設計判断をしません。コマンドの手順も載せません(コマンドの正本は CLAUDE.md の 9.3 節と `docs/phase7-embodied-reasoning.md` です)。

---

### 1. この Part のまとめ

1. **実行の規模。** ER-Sim-Bench の基本 run は 1 回だけ(`thinking_level low`、1 視点 `third_person_cam`、320 x 240、1 repeat)。255 エピソード(サンプル 200 + 反事実ホスト 55)、2,417 items(2,416 ok、1 failed)。支出は A6 本体 $38.8232、パイロット込みで約 $40.47(`docs/plans/decisions-2.md` D-083、`docs/plans/log-phase-7-4.md`)。
2. **ER が強い領域は空間の指し示し。** `point_named` の hit rate は 0.895 [0.845, 0.930]、`point_all` の precision は 0.896 [0.845, 0.930]、recall は 0.889 [0.838, 0.926]。出典は `data/reports/p7/er-bench/gemini-robotics-er-2-preview__erb-v1__acd6c44b/report.md`。
3. **成否・時刻・進捗は自明な解以下または同等。** `outcome_binary` は 0.620 で、サンプルの「常に失敗と答える」0.790 より低い。`progress` は 0.330(最頻バケット 0.323)。`failure_time` は 0.112(最良の定数 0.560)(`data/reports/p7/calibration/calibration.md`、`calibration-baseline.md`)。
4. **ER は `collision` と一度も答えず、`unclear` も使わない。** `outcome_mode` の collision recall は 0/37。対象が見えない時に点を返さない「正しい拒否」は 18/39 = 0.462 で、ER は可視性・存在の oracle として使えない。
5. **ローカル baseline(Qwen2-VL-2B 4bit)は「安い代替モデルの基準」にならない。** 定数回答に近い床(progress は常に `0-20`、counterfactual は常に A)で、392 items が `invalid_output`。ER は 13 能力のうち failure_time 以外で baseline と同等以上(区間の分離は 11/13、counterfactual は区間が重なる)。
6. **受理された信頼ポリシー(D-086、2026-12-21)。** 412 セル中、`audit_only` 400、`soft_boost` 9、`pseudo_label` 3、`hard_filter` 0。付与は `point_named` と `point_all` の scenario/shape/robot 層だけ。`outcome` 系、`progress`、`boxes`、`count`、`contact`、`trajectory`、`completion`、`failure_time`、`counterfactual` は行なし(`audit_only`)。
7. **注釈監査。** 259 エピソードを選び、192 件を listed(不一致候補)。トリアージの分類は detector_gap 14、label_policy 86、er_error 67、render_issue 25。**確認済みの注釈欠陥は 13/192 = 0.068 [0.040, 0.112]**(D-10 の文字通りの定義では 100/192 = 0.521)。対照(control)の確認欠陥は 0/60。
8. **監査で見つかった実在の問題(B-85)。** shelf/stack の `failure_mode=drop` が、解放時の 2〜4 mm の「着地」を drop と誤ラベルしている。コーパス全体(6,000)で shelf/stack の drop ラベル 112 件のうち 54 件が着地(ゴール達成で終了)。支持面基準に直すとラベルが 71〜86 件変わる(6,000 の 1.2〜1.4 %)。直し方は設計判断待ち。
9. **Franka の `point_all` 精度差(0.816 対 ur5e 0.996)の原因は ER ではなく描画物。** 手首の rangefinder の光線が黄色い線として描かれている(B-91)。当初の仮説(`table_top` への誤爆)は 2 px の膨張に由来する見かけの誤りだった。
10. **未確立のこと。** run 間分散は未測定(repeat なし)、thinking・解像度・視点・code_execution の ablation は 1 つも走っていない、信頼ポリシーの付与は 1 run・1 partition にだけ有効、実機映像への転移は未測定。

---

### 2. 目的と仮説

#### 2.1 何を問うたか

RoboSearch は全エピソードに物理正解値を持っています(セグメンテーション、深度、500 Hz のポーズと接触、イベント、結果)。ER は「正解値のない映像」(アップロード画像・動画、将来の実機映像)を推論できるとされています。Phase 7 の命題は次の一文です(`docs/spec/phase7-embodied-reasoning.md` 4.8.1)。

> 物理正解値で ER を較正し、較正した ER を、正解値のない領域で使う。

したがって workstream A(ER-Sim-Bench)の問いは「ER は、能力ごと・層ごとに、どこまで正解値に一致するか。その結果、どの使い方(filter / boost / pseudo-label / 監査)を許してよいか」です。workstream C1(注釈監査)の問いは「ER の不一致リストは、物理注釈の欠陥を見つける道具になるか」です。

設計原則(同 4.8.3)のうち、この Part に関係するのは次です。P1「正解値で済むことに ER を使わない」、P2「較正してから使う」、P3「検索の提供経路には載せない」、P4「出力はレイクのデータとして保存する」、P6「guard を通し、partition を混ぜない」、P8「ローカルで足りるならローカルを使う」。

#### 2.2 何が事前に固定され、何が事後に決まったか

**ここは正直に書きます。** ER-Sim-Bench には、「仮説 H1 が +x ポイント以上」のような確証的な事前登録(Phase 8 の `casp-v1` で行ったもの)はありません。固定されたのは次の「設計と閾値」です。

事前に固定されていたもの(`docs/decisions/0023-embodied-reasoning-er2.md`、2026-12-18 受理、2026-12-19 の追補 A-1〜A-17 を含む):

- 要求設計 D-1: 能力ごとのプロンプト id、出力トークン上限(1,024 / 2,048 / 3,072)、keyframe 規則、thinking `low`、`store=false`。
- 正解値の定義と閾値 D-3(`min_visible_px` 30、`hit_dilation_px` 2、IoU 0.5、`hold_sec` 0.5 s など)と、実データでの確認 A-8。
- サンプルと統計 D-4: 200 エピソード、シード 7001、Wilson 95 %、2,000 回の episode bootstrap、20 未満の層は `insufficient`。
- 信頼 tier の閾値 D-9: `hard_filter` ≥ 0.95、`pseudo_label` ≥ 0.85、`soft_boost` ≥ 0.80(いずれも Wilson 下限)、層の最小 n は 20。結果を見る前に決めた値です。
- 反事実項目は base rate 0.5 に対する正答率で評価する。
- 監査の不一致規則 a/b/c と `max_time_gap_sec` 1.5 s、層 S1〜S5 と対照 60(D-10)。
- 合格条件 G7(D-13): G7-3「オフラインで同一ダイジェストが再生成される」、G7-4「全能力・全層に n と区間(または `insufficient`)がある」、G7-7「監査の分類と精度」。

事後に決まった・事後に加わったもの:

- **信頼ポリシーの規則 R2(自明解による拒否権)、R4(昇格できる次元の制限)、R5、R6(no-skill 分離)。** 結果(`calibration.md`)を見てから導入された(A-51)。R0 と R1 は D-9 のまま。
- **自明解(always-failure、最頻バケット、定数フレームなど)。** サンプル自体から計算した比較対象で、定数の選択(約 12 個からの最良)は事後で、baseline 側に有利に出る(= 保守的な拒否権)と出典自身が注記している。
- **boxes の再採点(ラベル非依存など)。** 探索的な事後分析で、事前登録された指標ではない。

#### 2.3 成功の基準

D-9 の tier 閾値と、G7-3 / G7-4 / G7-7(上記)です。「ER が良い」という合格基準は置かれていません。結果として「どの能力が使えるか」が決まる設計です。

---

### 3. 方法

#### 3.1 データとサンプル

- コーパス: `bench-diverse`(6,000 エピソード、うち描画済み 600)。サンプルは描画済み 600 のうち 200(`docs/decisions/0023-embodied-reasoning-er2.md` D-4)。
- 層化: シナリオごとに 29 が 4 つ、28 が 3 つ(合計 200)。シナリオ内は「まれな値を優先する貪欲法」で、shape、material(`none` も 1 つの値)、controller style、robot、lighting preset、distractor の個数帯、outcome(success または失敗モード)を最大化。シードは `np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(TAG,)))`、TAG 1 がサンプル。
- 実測のサンプル構成(`docs/plans/log-phase-7-2.md` の P7-A2 行): シナリオ 29/29/29/29/28/28/28、robot 100/100、outcome は collision 37、drop 43、slip 36、success 42、timeout 42。入力順を逆にしても同一サンプル。
- 反事実項目: 57 ペア(friction 19、mass 9、target_object(shape)20、controller_style 9。`log-phase-7-2.md` の P7-A2 行)。採点対象は 255 エピソード = サンプル 200 + サンプル外の反事実ホスト 55(`report.md` 冒頭)。
- 層の次元: scenario(7)、shape(5)、material(metal、none、plastic、rubber、wood)、controller_style(3)、robot(2)、lighting_preset(5)、outcome(5)。報告書は全能力 × 全層を出します。

#### 3.2 能力と項目(prompt version `erb-v1`)

出典: ADR-0023 D-1。カメラは `third_person_cam`(320 x 240、拡大しない)。位置と時刻の契約は後述(3.3)。

| 能力 | prompt id | 入力 | 備考 |
| :--- | :--- | :--- | :--- |
| point_named | `erb-point-named-v1` | K0、K1、K2 の各 1 リクエスト | 「Point to the {shape word}.」。先頭の点を採点、余分な点は数える |
| point_all | `erb-point-all-v1` | K1 | 公開プロンプト「Point to no more than 10 items ...」 |
| boxes | `erb-boxes-v1` | K1 | 「Detect all objects ... return bounding boxes.」 |
| temporal(outcome、completion、failure_time) | `erb-temporal-v1` | 2 fps の全フレーム + タスク文 | エピソードごと 1 回 |
| progress | `erb-progress-v1` | 全体の 1/3、2/3、3/3 までのフレーム(A-11) | 5 バケット |
| moment_mp4 | `erb-mp4-v1` | 保存済み MP4 バイト列 | 公開数値との比較用(報告のみ) |
| trajectory | `erb-traj-v1` | K0 | bin_place、shelf_place、stack、cluttered_pick のみ(114 件) |
| count | `erb-count-v1` | K0 | 可視数 ≥ 2(cluttered_pick、stack)(57 件) |
| contact | `erb-contact-v1` | K1 | K1 で grip-対象の接触がある場合(189 件) |
| counterfactual | `erb-cf-v1` | 2 つの t=0 フレーム A/B と軸の値(文字) | 「どちらが失敗するか」(57 ペア) |

keyframe の定義: K0 は最初の保存フレーム、K1 は最初の `CONTACT_START` 以後の最初の保存フレーム(A-1、600 エピソード中 571 で接触が成立。最近傍フレーム方式だと 342)、K2 は最後の保存フレーム。2 fps の keyframe には `F{j:02d} t=...s` のラベルを付け、ER は **ラベル** で答える。時刻は常に保存済みの `frame_timestamps_sec` に戻す(不変条件 2)。項目数は prompt id ごとに point_named 600、point_all 200、boxes 200、temporal 200、progress 600、mp4 200、traj 114、count 57、contact 189、cf 57(合計 2,417。ローカル baseline の項目数 2,217 に mp4 の 200 を足した値と一致、`calibration-baseline.md`)。

#### 3.3 正解値の定義(要点、ADR-0023 D-3)

| 量 | 定義 |
| :--- | :--- |
| 可視 / mask / box | 保存済みセグメンテーションで当該 entity の geom が占める画素。可視は `min_visible_px` 30 画素以上(320 x 240。面積で比例) |
| point hit | 点が entity mask を `hit_dilation_px` 2 px だけ膨張した領域に入る |
| box match | 同じ label family の中で Hungarian 対応、IoU ≥ 0.5。precision = matched/returned、recall = matched/truth |
| count | 可視の対象・distractor・obstacle・stack_base(robot、table、bin、shelf は数えない) |
| contact | K1 の物理ステップでの gripper-対象の MuJoCo 接触位置を投影した点の平均。10 px 以内(320 幅換算)が primary |
| trajectory(2D) | 始点が対象上、終点が目標領域内(cluttered_pick は終点なし)、線分が障害物画素を通らない。全適用テストを満たす場合に valid |
| completion time | `task_success` エピソードのみ。ゴール述語 `G` が `hold_sec` 0.5 s 成立した最初の保存時刻。失敗エピソードは null |
| failure time | 失敗エピソードで `failure_mode` に整合する monitor の onset(drop、collision、slip の onset)。timeout と none は null |
| progress | 保存済み `event_phase` 窓から 5 バケット。RECOVERY の窓と、topple 後の push_slide は `ambiguous`(除外して数える) |
| outcome の対応 | `success` → `none`(`task_success` true)、`object_dropped` と `object_toppled` → `drop`、`collision` → `collision`、`not_completed` → `timeout` か `slip`(どちらでも一致)。`unclear` は binary では誤り扱い |

#### 3.4 採点と統計

出典: `docs/decisions/0023-embodied-reasoning-er2.md` D-4、A-12、`calibration.md` 0 節。

- 率は Wilson 95 % 区間。同じエピソードに複数項目がある能力では、プールした率 `p = k/N` と「エピソード数 E」から `k_eff = round(p x E)`(Python の round、half-even)を使い、区間と信頼 tier の下限を同じ値から出す(A-12)。
- 平均は episode 単位のシード付き bootstrap(2,000 回、2.5/97.5 パーセンタイル)。
- 20 未満の層は `insufficient`。層は同じエピソードを 7 通りに切ったもので、セルは独立ではない。約 400 セルを見ており、多重比較の補正はない(出典 `calibration.md` 0 節)。
- 報告書は lake の記録からオフラインで再生成でき、ダイジェストが一致する(G7-3)。evaluator がオフライン再生成で `b150bc299f6260849eb4cbd7309b532c7dd0dbd438480c0c68e135f008a4baf6` の一致を確認(ER)。ローカル baseline も `f44356a24ffdc7c9048ac2cbba4e015c6a8dc238aa91c8df4f69b0090ccd656b` の一致を確認(`calibration-baseline.md` 0 節)。

#### 3.5 ローカル baseline

固定された `mlx-community/Qwen2-VL-2B-Instruct-4bit`(revision `01af461c...`)、貪欲デコード、無料、同じ options hash `acd6c44bbac80c3a`、同じサンプル。動画は読めないため `erb-mp4-v1` の 200 件は未実施。失敗の項目は「採点しない」(0 点扱いではない)。出力上限は `er_baseline.extra.max_new_tokens: 1024` で、リクエスト側の上限(boxes、count、point-all は 2,048、trajectory は 3,072)より小さい。この実効上限は options hash に記録されない(`calibration-baseline.md` 0 節、ADR A-56 項目 1)。

#### 3.6 コストの管理

- **guard。** 有料呼び出しはすべて `ApiGuard.call` を通る。`ROBOSEARCH_ALLOW_API` または allow フラグ、価格エントリ(`configs/api_prices.yaml` はユーザーだけが埋める)、永続・追記専用の ledger、response cache、予算上限が強制される(CLAUDE.md 2.2)。サブエージェントは API を使わず、有料 run を実行するのは orchestrator だけ(D-078、D-082、D-083)。
- **承認の段階。** 予算(タスク別の上限)は D-078 で承認(`er_bench` $45、`er_judge` $75、`er_annotate` $10、`media_query` $5)。ただしこれは上限であって run の承認ではない。各 run は dry run を出力し、$1 または 1,000 呼び出しを超える場合はユーザーの承認(確認用の見積もり値と max-usd 上限の指定)が必要。
- **実績の流れ。**
  - パイロット(8 エピソード、95 リクエスト): 先に 71 呼び出しで max-usd 上限(1.2076)に当たって停止、支出 $1.2522。ユーザーが残りの再開(約 $0.4)を承認し、最終的に支出 $1.6439(見積もり $0.9661)。
  - A6(基本 run のみ): ユーザーが「標準価格・基本 run のみ(約 $42)」を選択(D-083)。確認用見積もり 42.4763、max-usd 43.5。グローバル予算はこのコマンドのためだけに 50 に上げた。2,322 件の新規呼び出し、すべて ok、支出 $38.8232(ledger)。
  - 合計 2,417 items = パイロット 95 + A6 新規 2,322(算術一致)。
- ablation(thinking、解像度、code execution、複数視点、repeat)と batch は、この方針により**走っていない**(D-083)。

---

### 4. 結果

出典の注記: 表は `report.md`(原本は `report.json`)から直接、または `calibration.md` の「`report.json` から生成」と明記された表から転記した。**[derived]** は evaluator が lake の記録からオフライン計算した値で、`report.json` に含まれない。

#### 4.1 実行の事実

出典: `data/reports/p7/er-bench/gemini-robotics-er-2-preview__erb-v1__acd6c44b/report.md`、`calibration.md` 0 節。

- partition: `gemini-robotics-er-2-preview__erb-v1__acd6c44b`、options sha256 `acd6c44bbac80c3a`、records digest `9558b04880017fa648b4dee9d02ec78dcc80c23edadf984d11d73455bb17b8c5`。
- 255 エピソード、2,417 items(2,416 ok、1 failed)。失敗 1 件は `erb-contact-v1/K1`、`error_class incomplete`(出力上限 1,024 到達)。応答テキストと usage が記録に残っていないため、原因は「推定」(thinking トークンが上限に数えられた可能性、仮定)。ログからは A6 の新規 2,322 件がすべて ok なので、この 1 件はパイロットで失敗した項目と考えられる(算術: 95 + 2,322 = 2,417。**推定**であり、出典はこの対応を明言していない)。
- `gt_unavailable` は全シナリオで 0(上限 0.05)。
- 1 repeat、served model version は 1 種類。run 間の非決定性は測っていない。

#### 4.2 能力別のヘッドライン

出典: `data/reports/p7/calibration/calibration.md` 1 節(`report.json` から `scripts/headline_tables.py` で生成)。区間は 95 %。n units は episode(counterfactual はペア、count と contact は item)。

| capability | primary metric | n units | 値 | 95 % 区間 | 他の指標(値, n) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| point_named | 最初の点が対象上にある率 | 200 | 0.895 | [0.845, 0.930] | empty 0.000; extra_points 0.045; pixel_distance 4.649 px(平均); refusal_correct 0.462 (n=39) |
| point_all | 返した点が item 上にある率(precision) | 200 | 0.896 | [0.845, 0.930] | n_returned 2.895; recall 0.889 (379 entities) |
| boxes | IoU ≥ 0.5 の precision(同じ label family) | 200 | 0.492 | [0.422, 0.559] | recall 0.254(truth box 836); matched pair の mean IoU 0.903(212 pairs) |
| count | 正確な個数の一致率 | 57 | 0.719 | [0.592, 0.819] | abs_error 0.298; signed_error -0.228(過少) |
| contact | 10 px 以内(320 幅) | 188 | 0.516 | [0.445, 0.586] | error_px の中央値 9.046、平均 10.300 |
| trajectory | 2D の valid 率 | 114 | 0.588 | [0.496, 0.674] | start_on_object 0.605; end_in_region 0.965 (n=85); clear_of_obstacles 0.912 |
| outcome_binary | 二値の成否の正答率(unclear は誤り) | 200 | 0.620 | [0.551, 0.684] | unclear_rate 0.000 |
| outcome_mode | 失敗モードの一致率 | 200 | 0.415 | [0.349, 0.484] | recall: none 0.857、slip 0.639、drop 0.279、timeout 0.286、collision 0.000 |
| completion(keyframe ラベル) | 真値から 1 s 以内(null は外れ) | 42 | 0.619 | [0.468, 0.750] | 0.5 s 以内 0.071; MAE 1.106 s (36); null_correct 0.557 (n=158) |
| failure_time | 真値から 1 s 以内(null は外れ) | 116 | 0.112 | [0.067, 0.182] | MAE 1.620 s (21); null_correct 0.869 (n=84) |
| progress | 5 バケットの厳密一致(ambiguous 130/600 カットを除く) | 177 | 0.330 | [0.263, 0.400] | 平均バケット距離 1.285 |
| progress_within1 | 1 バケット以内 | 177 | 0.647 | [0.571, 0.711] | |
| counterfactual | base rate 0.5 に対する正答率(ペア) | 57 | 0.754 | [0.629, 0.848] | monotone prior の正答率 0.714 (28 ペア); 下限は 0.5 超: はい |
| moment_mp4(報告のみ) | 公開 MP4 プロンプトで 1 s 以内 | 42 | 0.714 | [0.564, 0.828] | 0.5 s 以内 0.357; MAE 0.737 s (39); null_correct 0.475 |

注: `progress` の `n units` 177 はスコア対象カットがあるエピソード数(E)。カット全体は 600、ambiguous を除くと 470。

#### 4.3 層別の主な結果

出典: `report.md`(各 capability の層別表)。n は units。

**point_named(シナリオ別、primary = 最初の点の hit rate)**

| scenario | n units | 値 | 95 % 区間 |
| :--- | ---: | ---: | :--- |
| pick_and_place | 29 | 0.988 | [0.883, 1.000] |
| shelf_place | 28 | 0.987 | [0.879, 1.000] |
| lift_and_hold_with_disturbance | 29 | 0.973 | [0.828, 0.994] |
| push_slide | 28 | 0.973 | [0.823, 0.994] |
| bin_place | 29 | 0.833 | [0.655, 0.924] |
| stack | 28 | 0.793 | [0.605, 0.898] |
| cluttered_pick | 29 | 0.741 | [0.543, 0.853] |

shape 別: box 0.740 [0.597, 0.838] で n=49、capsule 0.958、cylinder 0.936、ellipsoid 0.978、sphere 0.932。lighting では cool 0.832 [0.700, 0.919] が最低だが他の preset と区間が重なる。robot は franka 0.882、ur5e 0.908。

**point_all(robot 別)**: franka_panda 0.816 [0.733, 0.883]、321 点。ur5e_2f85 0.996 [0.963, 1.000]、258 点。区間は重ならない。

**outcome_binary(outcome 別)**: success 0.857 [0.722, 0.933] で n=42、slip 0.694、collision 0.622、timeout 0.548、drop 0.395 [0.264, 0.544] で n=43。material=metal 0.915(n=47)は見かけ上最良だが、metal は 47 エピソード中 successes が 3 で、「常に失敗」でも 44/47 = 0.936 になる不均衡のアーティファクト(`calibration.md`)。

**outcome_mode の recall**: none 0.857(n=42)、slip 0.639(36)、drop 0.279(43)、timeout 0.286(42)、collision 0.000 [0.000, 0.094] で n=37。shape=capsule の一致率は 0.114 [0.045, 0.260] で n=35。

**counterfactual(軸別、いずれもペア数が小さい)**: surface_friction 18/19(0.947)、object_mass_kg 9/9(1.000)、target_object 15/20(0.750)、controller_style 1/9(0.111 [0.020, 0.435])。シナリオ別の stack は 0/7(`report.md`)。

層の最良・最悪(n ≥ 20 かつ `insufficient` でない層)の一覧は `calibration.md` 2 節にある。主な例: `boxes` の最良は scenario=stack 0.767、最悪は scenario=lift_and_hold_with_disturbance 0.188 [0.08, 0.35]。`contact` の最悪は shape=capsule 0.273(n=33)。`trajectory` の最悪は scenario=cluttered_pick 0.103 [0.04, 0.26] で n=29。`progress` の最良は outcome=success 0.714、最悪は outcome=slip 0.077。

#### 4.4 自明な解との比較

出典: `calibration.md` 4 節(自明解は同じ 200 エピソードで evaluator が計算した **[derived]**。定数は事後に選んだもので、比較される側(baseline 側)に有利)。

| capability | ER | 同じサンプル上の自明な解 | 判定(出典) |
| :--- | ---: | ---: | :--- |
| outcome_binary | 0.620 | always-failure 0.790(ゴール成立の 31 件の失敗を除くと 0.751) | 自明解より下 |
| progress(厳密) | 0.330 | 最頻バケット 0.323 | 自明解と同等 |
| progress_within1 | 0.647 | 最良の定数バケット 0.651 | 自明解と同等 |
| count | 0.719 | シナリオごとの最頻個数 0.439 | 全体では上。stack では同等(16/28 対 15/28) |
| counterfactual | 0.754 | 設計の base rate 0.5; always-A 0.596(p = 0.093) | 0.5 より上。always-A とは有意差なし |
| outcome_mode | 0.415 | 最頻モード(drop、43/200)0.215 | 上。ただし collision recall 0 |
| completion の null の扱い | 0.557 | 該当なし | 失敗エピソードの 44 % に完了時刻を答える |

追加の測定(`calibration-baseline.md` 1 節): completion は最良の定数フレーム 24/42 = 0.571 に対し ER 0.619(対応のある exact McNemar p = 0.804、ER のみ正解 9、定数のみ正解 7)。failure_time は最良の定数 65/116 = 0.560 に対し ER 0.112(ER のみ正解 6、定数のみ正解 58)。

#### 4.5 失敗カタログ(F1〜F10)

出典: `calibration.md` 5 節。測定と、出典の解釈を分けて書きます。

| id | 現象(測定) | 出典の解釈・状態 |
| :--- | :--- | :--- |
| F1 | 失敗 1 件: `erb-contact-v1/K1` が `incomplete`。progress 項目 600 件中 36 件が 1,024 上限の 90 % 以上(最大 out+thought 998、thought 平均 407) | 解釈: 再実行すれば progress が数件欠ける可能性。上限を上げると新 partition(D-6) |
| F2 | 返された boxes 431 件のうち 95 件(22.0 %)のラベルが "K1"(keyframe タグの写し)、129 件(30 %)がラベル family なし | 公式 precision 0.492、ラベル非依存の事後再採点 0.817(探索的) |
| F3 | franka の `point_all` 誤り 59 件(label「yellow stick」48) | 当初は `table_top` と記載。後に B-91 で rangefinder の光線と判明(6.4 節) |
| F4 | `point_named` の誤り 59 件のうち 51 件(86 %)が「その shape 語でも呼べる別の entity」に当たる(bin 14、stack base 16、obstacle 11、distractor 10)。table 4、robot 4 | 解釈: 知覚ではなく、プロンプトが形だけで対象を指名しているための曖昧さ |
| F5 | outcome: ER は success と 106/200 件で答える(真は 42)。`collision` を答えない。ゴール述語が偽の drop 34 件のうち 17 件を success と判断。ゴール成立の失敗 31 件はすべて success と判断 | 31 件は label policy(ADR A-8 の予測)で ER の誤りではない |
| F6 | progress: 470 カット中 297 件を `80-100` と答える(63 %)、`0-20` は 1 件。真値 `20-40` を `80-100` と答えた例が 94/123 | 最頻・定数と同等 |
| F7 | 時刻: failure_time 0.112。失敗 158 件のうち 70 件(= 1 - null_correct)で完了時刻を出す。0.5 s 以内 0.071 | 解釈: ER の失敗時刻は使えない |
| F8 | count: stack で「2」と答えるのが 24/28 件、真は 3 が 15 件 | 過少計数 |
| F9 | counterfactual の controller_style: 1/9 正解。ER は積極的な試行を 8/9 で選ぶ | 解釈: スタイル名の意味的な先入観(cautious 側が 9 中 7 で失敗) |
| F10 | scorer の性質(ER の誤りではない): boxes の真値に robot と table_top が各フレーム 1 つずつ入る(truth 836 のうち 400)。ER は table を返さないので recall の上限は 636/836 = 0.76。contact の閾値は中央値に重なる。progress の 21.7 % が ambiguous | boxes recall と contact の読み方に影響 |

#### 4.6 拒否(refusal)

出典: `calibration.md` 3 節。対象が見えないとき(39 件、可視性はセグメンテーションで決め、ER では決めない)は点を返さないのが正解。`refusal_correct` = 18/39 = 0.462(Wilson [0.325, 0.627]、38 units)。ER は 53.8 % の不可視ケースでも点を返す。39 件のうち 38 件が最後の keyframe K2、1 件が K1。`point_named.empty` は 0.000 [0.000, 0.019]、`point_all.empty` と `boxes.empty` も 0。**解釈**: ER は可視性・存在の oracle として使えない。

#### 4.7 Ablation: 実施状況

ADR-0023 D-1 が定めた ablation 部分集合の計画と、実際の状況です。

| ablation | 計画(D-1) | 状況 |
| :--- | :--- | :--- |
| repeatability | 25 エピソード x 2 追加 run | **未実施** |
| thinking `high` | 50 エピソード | **未実施** |
| 640 x 480 解像度 | 50 エピソード | **未実施** |
| `code_execution` | 小さい対象 30 エピソード | **未実施** |
| wrist + third person の 2 視点 | 50 エピソード | **未実施** |
| batch | — | **未実施** |
| ローカル baseline | 200 エピソード | 実施(4.8 節) |

出典: `calibration.md` 0 節(「基本 run が唯一の run」)、`docs/plans/decisions-2.md` D-083、D-093(「プロンプト修正の再実行と ER ablation は未承認、『未測定』として記録」)。`docs/plans/tasks-phase-7.md` の行 `P7-A6` は説明文に ablation を含んだまま状態が DONE となっているが、実際に走ったのは基本 run だけである(出典間の記述の不一致。実績は D-083 と ledger が正)。ablation の費用見積もり(パイロットでの再見積もり、標準価格): thinking high 217 リクエスト 期待 $2.63(上限 $19.22)、repeat 100 リクエスト 期待 $1.26(上限 $2.76)、two_view 50 リクエスト 期待 $1.59(上限 $2.34)。ただしこれは古い推定器での dry run(`data/reports/p7/pilot/numbers.json` の `cli_dry_runs_old_estimator`)で、実測係数による再見積もりでは ablation 全体の期待値 $13.55(`projection.summary`)。

#### 4.8 ローカル baseline(Qwen2-VL-2B)との比較

出典: `data/reports/p7/calibration/calibration-baseline.md` 1〜3 節。

| capability(primary) | ER | baseline(report、n units) | 自明な解(同じ units) | 読み方 |
| :--- | :--- | :--- | :--- | :--- |
| point_named | 0.895 (200) | 0.004 (200) [0.001, 0.028] | baseline の中心点 (500,500) が点の 38 % | ER がはるかに上 |
| point_all precision | 0.896 (200) | 0.368 (140) [0.296, 0.454] | 最大 10 点の「散布」が床。sphere で 0.750 [0.551, 0.880] | precision は label 非依存で散布に有利。recall が有意義: ER 0.889 対 baseline 0.013 |
| boxes | 0.492 (200) | 0.000 (58) [0.000, 0.062] | baseline の有効 box 100 件のうち 56 が面積 0 | ER が上 |
| count | 0.719 (57) | 0.250 (56) [0.155, 0.377] | シナリオ別最頻 0.439、常に 3 は 0.263 | baseline は常に 3 のレベル |
| contact | 0.516 (188) | 0.000 (188) | baseline の点の 70 % が (500,500) | ER がはるかに上 |
| trajectory | 0.588 (114) | 0.000 (5) | 114 件中 5 件のみ回答(4.4 %) | 比較不能 |
| outcome_binary | 0.620 (200) | 0.275 (200) [0.218, 0.341] | always-failure 0.790 | 両者とも下。baseline は 185/200 で success |
| outcome_mode | 0.415 (200) | 0.235 (200) | 最頻モード 0.215 | baseline は最頻と同等 |
| completion | 0.619 (42) | 0.238 (42) | 定数フレーム 0.571 | ER は定数と同等 |
| failure_time | 0.112 (116) | **0.293 (116)** [0.218, 0.382] | 定数 0.560 | **baseline が上**(対応ブートストラップ差 -0.181 [-0.293, -0.078]) |
| progress 厳密 | 0.330 (177) | 0.117 (177) | 最良の定数 0.323 | baseline は常に `0-20`(461/470) |
| counterfactual | 0.754 (57) | 0.596 (57) [0.467, 0.714] | always-A 0.596 | baseline は 57/57 で A。対応差 0.158 [0.000, 0.316] で境界 |

区間の分離(unpaired、**[derived]**): ER が区間ごと baseline より上なのは 13 能力中 11、counterfactual は区間が重なり、failure_time は baseline が上。

baseline の失敗(392 items すべて `invalid_output`):

| prompt id | items | failed | 率 |
| :--- | ---: | ---: | ---: |
| erb-traj-v1 | 114 | 109 | 0.956 |
| erb-boxes-v1 | 200 | 142 | 0.710 |
| erb-point-all-v1 | 200 | 60 | 0.300 |
| erb-point-named-v1 | 600 | 79 | 0.132 |
| erb-count-v1 | 57 | 1 | 0.018 |
| erb-contact-v1 | 189 | 1 | 0.005 |
| erb-progress-v1 / erb-temporal-v1 / erb-cf-v1 | 600 / 200 / 57 | 0 / 0 / 0 | 0.000 |

出力の縮退(測定): progress の 98.1 % が `0-20`、counterfactual は 57/57 が A、temporal の outcome は 185/200 が success、completion_frame は 155/200 が F00。

**解釈(出典 evaluator)**: baseline は「安い VLM に何ができるか」の基準ではなく、定数回答に近い「床」である。通せたことは、ER の成績が自明な解より上かどうかについて、自明な解の比較(4.4 節)以上の情報を足さない。また baseline の失敗の生のテキストは lake に保存されておらず、失敗原因(長すぎるリスト、角の入れ替わり、1,024 での切り詰め)の仮説 H1〜H3 は分離できない。

測定の追加: failure_time は「早い時刻を答える」ことが得点になる指標で、baseline は null を一度も答えず(null_correct 0/84)、早いフレームを答える。ER は 200 件中 168 件で null を答える。このため ER の 0.112 は定数よりも低い。

#### 4.9 トークンと費用の実測(パイロット)

出典: `data/reports/p7/pilot/numbers.json`、`docs/plans/log-phase-7-4.md`。

- 320 x 240 の 1 フレームは 1,075 トークン(設計時の推定は 258)。動画は約 60.7 トークン/秒(推定: 1 クリップ 3,374 に対し実測約 800)。パイロットで入力トークンは推定の約 3 倍。
- パイロット 95 リクエスト: 支出 $1.6439(ledger の usage 行 95、ledger と lake が一致)、推定は $0.9661。
- 実測係数による基本 run の再見積もり(標準価格、パイロット実績込み): 期待値 $40.32、悲観値 $47.47、上限 $67.03(`projection.summary`)。実際の A6 の支出は $38.8232(パイロット $1.6439 を足すと約 $40.47)。
- 出力上限の余裕(パイロット 8 エピソードの測定): 出力+thought が上限に占める最大割合は progress の 0.713 が最大。基本 run では progress 項目 600 件中 36 件が上限の 90 % 以上に達した(`calibration.md` F1)ので、上限が十分とは言えず、繰り返せば数件は欠ける可能性がある。

---

### 5. 信頼ポリシー

#### 5.1 何が受理されたか

2026-12-20 に architect が ADR-0023 追補 A-50〜A-58 と `configs/pipeline/er/trust_policy.yaml`(生成物)を提案し、**ユーザーが 2026-12-21 に「案どおり承認する」と受理した**(D-086)。内容は変えていない。生成ファイルは `n` と `successes` だけから Wilson 下限と tier を導出し、`TrustPolicy` が再検証する(手書き不可)。

#### 5.2 規則 R0〜R6

出典: ADR-0023 A-51。規則は順に適用され、後の規則は tier を下げることしかできない。

| 規則 | 内容 | 状態 | 効いた対象 |
| :--- | :--- | :--- | :--- |
| R0 | セルの Wilson 95 % 下限の tier(D-9、`min_n` 20) | そのまま採用 | 全セル |
| R1 | default 行 = 全体の下限を、scenario・shape・robot の最悪層の率で上限とする | そのまま採用 | default 行 2 つともが `audit_only`(point_named は cluttered_pick 21/29、point_all は lift_and_hold 23/29 に制限される) |
| R2 | 自明解による拒否権。全体の点推定が最良の自明な定数以下、または対応のある検定で定数との差が exact McNemar p ≥ 0.05 なら、その能力は全セルに付与なし(行を作らない) | 採用し**拡張**(completion と failure_time に) | outcome_binary、progress、progress_within1、completion(p = 0.804)、failure_time(0.112 ≤ 0.560)。counterfactual も p = 0.093 で該当 |
| R3 | `hard_filter` はどこにも付与しない | 採用 | point_all の `robot=ur5e_2f85`(100/100、下限 0.963)は機械的には `hard_filter` だが付与しない |
| R4 | scenario・shape・robot の層だけ付与可。material、controller_style、lighting_preset、outcome は `audit_only` | 採用 | 約 400 の相関したセルの中で偶然の昇格を避ける。outcome は消費側が学びたいラベルそのもの |
| R5 | 文書化された artefact で偏ったセルは、偏った側を昇格しない | 採用 | point_all の `robot=franka_panda`(黄色い線)は `audit_only` |
| R6 | no-skill 分離(新規)。no-skill で到達できる指標の能力では、ER の下限が同じセルのローカル baseline の Wilson 上限を超えること | 追加 | point_all のみ。`shape=sphere`(ER 下限 0.8547 対 baseline 上限 0.880)は付与しない |

セルの数(ADR A-52): 機械的(R0、R1)は `audit_only` 387、`soft_boost` 19、`pseudo_label` 5、`hard_filter` 1。evaluator の提案(R0〜R5)は 398 / 9 / 5 / 0。**採用された最終ポリシー(R0〜R6)は 400 / 9 / 3 / 0**。

#### 5.3 付与された 12 セル

出典: ADR-0023 A-52(`successes / n units`、Wilson 下限)。

| 能力 | tier | セル |
| :--- | :--- | :--- |
| point_named | `pseudo_label` | scenario=pick_and_place 29/29(0.8830)、scenario=shelf_place 28/28(0.8794)、shape=capsule 34/35(0.8547) |
| point_named | `soft_boost` | scenario=lift_and_hold_with_disturbance 28/29(0.8282)、scenario=push_slide 27/28(0.8229)、shape=cylinder 45/48(0.8316)、shape=ellipsoid 32/33(0.8468)、shape=sphere 33/35(0.8139)、robot=ur5e_2f85 91/100(0.8377)、robot=franka_panda 88/100(0.8019) |
| point_all | `soft_boost` | scenario=push_slide 27/28(0.8229)、shape=box 46/49(0.8348) |

`pseudo_label` は Phase 8 専用で、Phase 7 のコードはどの grant も読まない(A-55 (e)(f))。付与は有限の宣言であって、スイッチではない。

#### 5.4 `audit_only` のまま残るもの、その理由

| 能力 | 理由(測定) |
| :--- | :--- |
| outcome_binary、outcome_mode | 自明解以下(0.620 対 0.790)、collision を答えない |
| progress、progress_within1 | 定数と同等(0.330 対 0.323、0.647 対 0.651)。297/470 が `80-100` |
| completion、failure_time | 定数と同等または以下(R2 拡張) |
| counterfactual | 0.5 より上だが always-A に有意差なし(p = 0.093)。friction と mass の軸ではプロンプト文に変化した値が書かれている |
| boxes | ラベルのタグ汚染(22 %)と truth の構成。プロンプト修正は新 partition でユーザー判断 |
| count、contact、trajectory | 機械的にどのセルも `audit_only`。contact の閾値は中央値に重なる、trajectory は cluttered_pick で 0.103 |
| point_named の box、cluttered_pick、stack、bin_place | 下限 0.597、0.543、0.605、0.655。曖昧さ(F4) |
| material、controller_style、lighting_preset、outcome の全セル | R4 |

#### 5.5 識別ピンと、付与に付く条件

- ピン(A-53): partition `gemini-robotics-er-2-preview__erb-v1__acd6c44b`、モデル `gemini-robotics-er-2-preview`、prompt `erb-v1`、options sha256 `acd6c44bbac80c3a407de8b130af0aabfc61962b6a2ec2d3a292a16490d17663`、response schema sha256 `e7561c6b55612b5c1dbc3ef076c23cc7756b67d3b5f031982e638a69d121d79a`、report digest `b150bc29...`。モデル id、prompt、option(cap、解像度、thinking、視点、keyframe 規則)、schema のどれが変わっても新しい partition になり、再測定と新しい追補が要る(ER rule)。
- 付与の条件(A-55): (a) 測定した構成だけ。(b) `point_named` の付与は、対象の可視性が物理またはセグメンテーションから既知であること(ER の拒否率は 0.462)。(c) shape 語が場面で曖昧でないこと。(d) `successes` は `k_eff` で、「29/29」は「ほぼ 1 件以内の誤り」であって 0 ではない。(e) `soft_boost` はランキングの prior で、filter ではない。
- default の扱い: 付与されないものは `audit_only`。`none` という tier はなく、「行なし」で表す。複数の層が分かっている消費側は**最も弱い**結果を使い、最良のセルは選ばない(A-54)。

#### 5.6 開いているリスク(ADR A-56、決定ではなくボードへの記録)

1. options hash が baseline の実効 cap を記録しない(R6 の根拠が間接的)。
2. Franka の黄色い線(B-91 参照)。スコアラー側の再採点は API 呼び出し不要だが新しい report digest になる。
3. boxes の K1 ラベル汚染。プロンプト修正は新 partition でユーザー判断。
4. 「Point to the {shape}」の曖昧さ。役割・色で指名するプロンプトは新 partition・新規の有料 run。
5. baseline の失敗に生テキストがない。
6. 偶然の昇格と薄い余白: `point_named` の `robot=franka_panda` は下限 0.8019 で `soft_boost` の閾値 0.80 を 0.0019 上回るだけ。repeat run で安定性が分かる。
7. 契約がセルの上限(`max_use`)を表現できない(`schemas/er.py` の変更は architect の別タスク)。
8. 他の測定ギャップ(outcome、時刻、progress、counterfactual)には別のプロトコル(thinking、解像度、視点、動画)が必要で、そのどれも未実施。

---

### 6. 注釈監査(workstream C1)

#### 6.1 方法

出典: ADR-0023 D-10、`data/reports/p7/er-audit/gemini-robotics-er-2-preview__erb-v1__acd6c44b/summary.json`、`triage/triage.md`。

- **選択。** 描画済み `bench-diverse` から、疑わしい層を重複なく割り当てる(順序どおり): S1 = stack/shelf_place の drop(上限 60)、S5 = 一貫したイベントトークンがない失敗(上限 80)、S2 = `task_success` なのに `TANGENTIAL_SLIP`(上限 60)、S3 = ur5e_2f85 と capsule 対象(上限 60)、S4 = 特定シナリオの collision(上限 80)、対照 = どの層にも入らない無作為 60。上限合計は 300。選択後は 259 エピソード: S1 31、S2 22、S3 31、S4 61、S5 54、control 60(`summary.json`)。
- **質問。** 基本 run と同じ `erb-temporal-v1`(エピソードごと 1 回)。同じ partition を共有するので、基本サンプルのエピソードは再課金されない。支出が発生した呼び出しは 176 件(`log-phase-7-4.md`)。259 から 176 を引くと 83 エピソードが基本 run に既にあったことになる(算術による推定。出典は明言していない)。
- **不一致規則(いずれか 1 つ)。** (a) ER の二値の結果が `task_success` と矛盾、(b) ER の結果が `failure_mode` と一致しない、(c) ER の failure frame と検出器の失敗時刻が 1.5 s を超えて離れる。さらに `c_gap`: 検出器にイベントがないが monitor に onset がある場合の「検出器ギャップ候補」を、ER が失敗フレームを名指した時にリストする。
- **実行。** 2026-12-21、ユーザー承認(D-087)、176 呼び出しすべて ok、失敗 0、支出 $9.1542(見積もり $9.9755、上限 $13.052)。`er_annotate` の累計は $9.15(上限 40)。
- **ダイジェスト。** `disagreements.jsonl` の sha256 は `be5ca29a841f102fee15c56a5521ec0d6a0cd1635a5705c72a031679af378a94`、規則別の件数は a 98、b 176、c 20、c_gap 15(`summary.json`)。

#### 6.2 トリアージ(evaluator、2026-12-21)

- 192 件の listed(不一致候補)のそれぞれに、保存済みの物理とセグメンテーションに基づく決定的な規則(スクリプト 06)で分類を付け、層とクラスで無作為抽出した 74 件(シード付き)のうち **71 件は接触シートとテレメトリで目視**した。目視の結果が規則と違えば目視を採用。分類の根拠は 71 件が `visual+telemetry`、121 件が `rule(telemetry+segmentation)`。
- 4 つの分類: `detector_gap`(検出器の取りこぼし)、`label_policy`(ラベルの方針の問題)、`er_error`(ER の誤り)、`render_issue`(描画の問題。可視性はセグメンテーションで決める)。
- orchestrator のスポットチェック(D-10、タグ 6): 20 件を保存済みの証拠と照合し整合的だったが、フレーム単位の独立した再目視はしていない(20 件中 17 件は規則のみの行)。「部分的」と記録(`log-phase-7-4.md`)。

#### 6.3 層ごとの不一致率と対照

出典: `triage.md` 1 節、`derived/rates.md`。「listed」は a/b/c/c_gap のいずれか、「strict」は a/b/c のいずれか。

| 層 | n | listed | strict | 規則 a | 規則 b | c_gap で listed |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: |
| S1 stack/shelf の drop | 31 | 21/31 = 0.677 | 20/31 = 0.645 [0.469, 0.789] | 15/31 | 20/31 | 1 |
| S2 success なのに slip | 22 | 8/22 = 0.364 | 8/22 = 0.364 [0.197, 0.570] | 8/22 | 8/22 | 0 |
| S3 UR5e の capsule | 31 | 31/31 = 1.000 | 31/31 = 1.000 | 13/31 | 31/31 | 0 |
| S4 部品近くの collision | 61 | 60/61 = 0.984 | 60/61 = 0.984 | 24/61 | 60/61 | 0 |
| S5 トークンのない失敗 | 54 | 42/54 = 0.778 | 29/54 = 0.537 [0.406, 0.663] | 18/54 | 27/54 | 14 |
| **control** | 60 | **30/60 = 0.500 [0.377, 0.623]** | 30/60 = 0.500 | 20/60 | 30/60 | 0 |
| 全体 | 259 | 192/259 = 0.741 | 178/259 = 0.687 | | | |

対照との差(strict、Fisher の p): S1 +0.145(p = 0.27)、S2 -0.136(p = 0.32)、S3 +0.500(p < 1e-4)、S4 +0.484(p < 1e-4)、**S5 +0.037(p = 0.71)**。

**解釈(出典)**: S1・S2・S5 は対照を上回らず、生の不一致率には「信号がない」。S3・S4 の高さは構造的(規則 b は collision を ER の `collision` にしか対応づけないが、ER は collision モード 94 件中 1 件しか `collision` と答えない。94 件のうち 93 件は注釈が何であれ listed になる)。対照の率が高い(0.500)のは、対照自体が失敗中心(60 件中 49 件)で、ER がそのうち 20 件を success と答えるため。不一致率は ER の既知の弱さに支配される。

#### 6.4 分類の結果

出典: `triage/final_tables.md`。

| 分類 | n(192 中) | 割合 [Wilson] |
| :--- | ---: | :--- |
| detector_gap | 14 | 0.073 [0.044, 0.119] |
| label_policy | 86 | 0.448 [0.379, 0.519] |
| er_error | 67 | 0.349 [0.285, 0.419] |
| render_issue | 25 | 0.130 [0.090, 0.185] |

層別(listed): S1 21 = detector_gap 1 + label_policy 14 + er_error 5 + render_issue 1。S2 8 = render_issue 8。S3 31 = label_policy 24 + er_error 7。S4 60 = label_policy 25 + er_error 34 + render_issue 1。S5 42 = detector_gap 13 + label_policy 11 + er_error 10 + render_issue 8。control 30 = label_policy 12 + er_error 11 + render_issue 7。

分類の中身(規則の根拠文字列の集計、`triage.md` 2 節):

- **detector_gap 14**: S5 の push_slide の転倒 13 件(monitor の tilt が 45 度超で、`PhysicsEventType` に転倒トークンがない)と、shelf からの実際の drop 1 件(`OBJECT_DROP`/`GRASP_LOSS` なし)。
- **label_policy 86**: 42 件は「最後のサンプルでゴール述語が真、ER は success、ラベルは `task_success=false`(失敗イベントがゴールに優先する)」(collision 29、slip 9、drop 4)で、ER は見える終状態については正しい。29 件は ER が見える結果(落下・傾き)を答え、ラベルは先の原因を保持する(monitor の earliest-onset 規則)。12 件は T1 の欠陥(後述)、1 件は 30 mm の境界例、2 件は丸い物体の時刻差。
- **er_error 67**: 46 件は「粗いが誤りではない」(ER が `not_completed` と答える。collision または drop のラベルのエピソードで、タスクは確かに未完了。D-3 の対応は `not_completed` を timeout と slip にしか割り当てないので規則 b が立つ)。11 件は寛容側(物体が目標の許容の 2 倍以内にあり ER は success と読む)。9 件は目に見えて未配置・保持中なのに success。1 件は run で唯一の `collision` 回答で、衝突は見えない。
- **render_issue 25**: 11 件は `push_slide` で目標位置が描画されていない(S2 の 8 件すべてを含む)。13 件は最後のフレームで対象がカメラの視野外。1 件は 22 フレームすべてで画素 0(遮蔽)。

**監査自体の限界(出典の記載)**: 規則は最初の目視の後に改訂された(71 件のうち約 14 件が変わった)ので、最終の規則と目視の 71/71 一致は in-sample で精度の推定ではない。初回の一致は約 57/71(約 80 %)だが元ファイルが上書きされ概数。規則のみの 121 件は目視しておらず、そのうち 10〜15 % は分類が議論の余地ありと見込まれる。4 つの分類は重なり得る。トリアージは 1 人の evaluator によるもの。

#### 6.5 「注釈の問題を見つけた」精度

D-10 の式(`detector_gap` + `label_policy`)は、文書化された方針の事例もすべて命中に数える。そこで evaluator は欠陥の階層を付け、4 つの定義で精度を示した。階層は ER ではなく保存済みの物理から決める。

| 定義 | n(192 中) | 精度 [Wilson] |
| :--- | ---: | :--- |
| D-10 の文字通り: detector_gap + label_policy | 100 | **0.521 [0.450, 0.590]** |
| 確認済みの欠陥 T1 + T2 | 13 | **0.068 [0.040, 0.112]** |
| T1 + T2 + T3(文書化された転倒の語彙ギャップを追加) | 29 | 0.151 [0.107, 0.209] |
| T1〜T4(確認されない閾値境界の候補を追加) | 40 | 0.208 [0.157, 0.271] |

strict の 178 件に限ると、D-10 文字通り 86/178 = 0.483 [0.411, 0.556]、T1 + T2 12/178 = 0.067 [0.039, 0.114]。ER なしで保存済みの物理だけから出る発見は 101/192 = 0.526。

- **T1(12 件、確認済みの欠陥)**: stack/shelf で `failure_mode=drop` と `task_success=false` が付いているが、monitor の drop onset は**解放時の着地**(onset 時の垂直速度 -0.301〜-0.353 m/s、閾値 -0.3。その後 1.7〜3.9 mm 落ちて支持面に静止)。検出器は `CONTACT_END` だけ出していて正しい。原因は `OutcomeMonitor` が落下の高さを物体の開始高(テーブル上)から測るため(`outcomes.py` の 265、292 行付近)、高い棚や stack では `drop_min_height_m`(0.02 m)の条件が常に満たされること。12 件のうち 8 件は最後にゴール述語が真。ER は 11 件で success。
- **T2(1 件)**: shelf_place `01KB3W4Z49CGYG4X6TEKDH823T`、184 mm の実際の落下で `OBJECT_DROP`/`GRASP_LOSS` がない(ER は落下を F08 で答える)。
- **T3(16 件)**: monitor の転倒 onset が保存済みの tilt 45 度超過と 0.1 s 以内で一致するが、語彙にトークンがない。ER は 16 件中 13 件で失敗フレームを答え、monitor の onset との差は 0.11〜0.85 s。16 件のうち 14 件は capsule と ellipsoid(丸い物体が 45 度を超えて転がるのが失敗かどうかは方針の問題)。
- **T4(11 件)**: 閾値境界(slip 10 件、collision 1 件)で確認できない。

欠陥エピソードを含む層(259 全体): S1 13/31 = 0.419 [0.264, 0.592] は T1 + T2 の数、S5 16/54 = 0.296 [0.191, 0.428] は T1 + T2 + T3 の数、S2・S3・S4 と control は 0(S2 0/22、S3 0/31、S4 0/61、control 0/60 [0.000, 0.060])。S1 では、ER が不一致とした 21 件に確認欠陥 13 件(13/21 = 0.619)、不一致としなかった 10 件には 0(0/10)、Fisher の p = 0.0013。ただし**同じ 13 件は ER なしでも見つかる**。259 件全体での T1〜T3 に対する「listed」の感度は 29/29 だが、欠陥のない 230 件中 163 件も listed(0.709 [0.647, 0.764])で、listed が欠陥の確率を上げるのは、選択が欠陥をすでに集中させている層(S1、S5)に限られる。

**解釈(出典)**: 約 7 %(文書化された転倒ギャップを足して約 15 %)が確認された注釈欠陥で、ER の役割は裏づけ(T1 の 12 件中 11 件で ER が不一致、T2 で落下を名指し、T3 の 16 件中 13 件で転倒フレームを名指し)。生産的だった層は S1 と S5 で、S2・S3・S4 は欠陥ゼロだった。

#### 6.6 バックログ B-85〜B-91

出典: `docs/plans/backlog-2.md`、`data/reports/p7/er-audit/triage/b85-sizing/b85-sizing.md`。

| id | 内容 | 状態 |
| :--- | :--- | :--- |
| B-85 | shelf/stack の drop 誤ラベル(T1)。6,000 全数の replay(保存済み配列での monitor の代理再生。Pass 1 の再実行ではない)で規模を測定: drop ラベル 789 件のうち stack/shelf は 112 件(stack 47、shelf 65)。落下量は二峰性で、62 件が 1.7〜3.9 mm(着地)、5〜30 mm は 5 件、45 件が 30 mm 以上(実際の落下)。「着地かつ最後にゴール真」は 54/112 = 0.482 [0.392, 0.574]、X = 5〜20 mm で安定。支持面基準に直す案 V1 だとラベル 86 件が変わり(1.4 %)、footprint 考慮の V2 だと 71 件(1.2 %)。drop → success が 54、drop → timeout が 10、drop → slip が V1 で 22 / V2 で 7。だが V1 は 45 件の実落下のうち 19 件の drop ラベルを失い(V2 は 4 件)、単純な高さ基準の変更では足りない。監査サンプルは規模を過小評価(描画済み 12/31 = 0.387、非描画 51/81 = 0.630) | 未決: 設計判断(architect/dev-sim)とユーザー判断。Pass 1 のラベルが変わり、再 annotate と再 index が必要。ユーザー未承認(D-093「B-85 の relabel は未承認」) |
| B-86 | 転倒に検出器トークンがない(T3 の 16 件、14 件が capsule/ellipsoid)。T2 の実落下にトークンがない。`gt.yaml` の slip は `GRASP_LOSS` のみで、D-10 の S5 は両トークン | 未決: architect(転倒トークンと丸い形状の方針) |
| B-87 | D-10 の監査規則が注釈問題を過大評価する: 4 分類に欠陥の枠がない、規則 b が ER の `not_completed` を collision と矛盾扱い(46 件)、c_gap が一致も listed にする、S2・S3・S4 は発見なし。D-10 文字通り 100/192 = 0.52 対 確認欠陥 13/192 = 0.068 | 未決: ADR-0023 の D-10/G7-7 への追補(architect)。それまで監査を「検出器」として説明しない |
| B-88 | `push_slide` に目標位置の描画がなく、三人称カメラが押された・落ちた対象を失う(render 行 25 件中 13 件)。視覚ジャッジはこれらを採点できない | 未決: dev-sim の描画問題 |
| B-89 | judge/caption/agent の未実施部分(監査ではない。ここでは範囲外) | 別 Part で扱う |
| B-90 | 全体テストでの `test_pass2_shards_signals` のタイムアウト | 2026-12-22 に解決: 原因は exec をまたいで継承された `SIG_IGN`(バックグラウンド起動)。helper が signal 状態をリセットし回帰テストを追加 |
| B-91 | Franka の `point_all` の黄色い線の正体。手首の rangefinder の光線(MuJoCo が `mjVIS_RANGEFINDER` 既定オンで decor として描く。RGB と深度に載り、seg id は -2)。geom でも site でも body でもなく、`table_top` でもない(`table_top` に当たるという記録は 2 px の膨張で線に触れたことによる)。franka では手の横にはっきり見え(1 フレームあたり平均 104.7 画素の `-2`、ur5e は 12.9 で腕に隠れる)。franka の誤り 59 件のうち 55 件が `-2` 画素の 2 px 以内。再採点(保存データから): franka precision 262/321 = 0.816(公式)、光線上の点を無視すると 0.985、光線の 2 px 以内の点をすべて除くと 0.984。プール値は 0.896 から 0.991 / 0.990(推定、ER が光線のない画像を見たわけではない)。特定は消去法・色・seg の種別によるもので、フラグをオフにした描画では未確認 | 未決の 2 案: (a) `scene_option` で `mjVIS_RANGEFINDER` を切る(新しい描画は線がなくなるが、保存済み 10,100 エピソードには残り、ER の新 partition と有料 run が要る)、(b) スコアラー側で非 geom 画素の点を除外(事前登録された指標の事後変更、ADR 注記が要る)。決まるまで franka の `point_all` は 0.816 に注意書きを付けて報告 |

---

### 7. 発見(確立していること)

以下は「測定された事実」と「その事実に紐づく出典の解釈」を分けて書きます。

#### 7.1 ER の強み

- **空間の指し示し。** `point_named` 0.895 [0.845, 0.930]、`point_all` precision 0.896、recall 0.889。ローカル baseline は 0.004 と 0.013(recall)で桁違い。ピクセル誤差は keyframe が進むほど増える(K0 3.4 px、K1 4.8 px、K2 6.0 px [derived])。
- **知覚ではなく指名の曖昧さが弱点の主因。** point_named の誤りの 86 % が「その shape 語でも呼べる別 entity」。bin_place の誤り 14 件はすべて bin、stack の 17 件中 16 件は stack base、cluttered_pick の 22 件中 21 件は distractor か obstacle([derived]、`out_diag_pn.txt`)。「cool lighting」の落ち込み(0.832)も同じ構成(20 件中 19 件)で、他の照明 preset と区間が重なる。出典の解釈: 照明ではなく場面構成の違い。
- **box の位置合わせそのものは良い。** 対応づけた 212 ペアの mean IoU は 0.903。公式の boxes precision 0.492 は、ラベル(family 一致)の遵守と truth の構成を測っている面が大きい(ラベル非依存の事後再採点で precision 0.817。探索的)。
- **contact は「ほぼ正しい場所」。** 中央値 9.0 px、20 px 以内が 86 %([derived]。10 px の閾値が中央値に重なるので見出し値は閾値に敏感)。
- **counterfactual の friction と mass では高い。** friction 18/19、mass 9/9。ただしこれらの軸ではプロンプト文に変化した値が書かれているため、視覚だけの成績とは言えない。monotone prior が存在する 28 ペアでは ER 27/28 対 prior 20/28(ER のみ正解 7、prior のみ 0、exact p = 0.016)。
- **moment_mp4(公開プロンプト)。** 1 s 以内 0.714、MAE 0.737 s(39 件)。keyframe 方式の completion 0.619 / MAE 1.106 s と比べて良く見えるが、対応のある比較(keyframe のみ正解 6、MP4 のみ正解 10)は exact McNemar p = 0.454 で、n = 42 では有意でない。

#### 7.2 ER の失敗モード

- **成否への無頓着。** success と答える率が真の約 2.5 倍(106 対 42)、`collision` と `unclear` を使わない。ゴール述語が偽の drop 34 件のうち 17 件を success と判断。再現性のある「楽観」。
- **時刻のずれ。** failure_time 0.112、completion の 0.5 s 以内 0.071。失敗エピソードの 44 % で完了フレームを答える(幻覚)。
- **進捗は終盤に偏る。** 470 カット中 297 件が `80-100`。
- **スタイル名の意味的先入観。** counterfactual の controller_style で 1/9。
- **ラベル汚染。** 返した boxes の 22 % がプロンプトの keyframe タグ "K1" を自分のラベルにする。ローカル baseline も同じ現象を示す(point_named の点の 36.6 %、contact の点の 17.8 %)ので、ラベル付き keyframe プロトコルが引き起こす artefact。
- **拒否できない。** 不可視の対象でも 53.8 % で点を返す。
- **stack の過少計数。** 「2」と答える。

#### 7.3 baseline との関係

- ER は 13 能力中、failure_time 以外でローカル baseline と同等以上(counterfactual は境界)。ただし baseline は定数に近い床で、ER の成績が「ある程度良い」ことの証拠にはならない(自明解との比較が必要で、そこで ER は outcome・progress・completion・failure_time が自明解以下か同等だった)。

#### 7.4 注釈監査

- 監査は、保存済みの物理だけで見つかる実際の注釈欠陥(B-85 の着地誤ラベル)を、ER の不一致が裏づけた。しかし ER の不一致率そのものは、構造的に高い層(collision)を除いて対照を上回らなかった。
- ER の不一致 192 件のうち 92 件(0.479)は ER の限界(er_error)または描画の問題(render_issue)に使われた。
- label_policy の 86 件は、ラベルの意味の発見であって注釈の誤りではない: `task_success` は「失敗イベントがなくゴールを満たす」という意味で、「目で見て成功」ではない(ゴール述語が真の失敗 51 件のうち ER が success と答えるのは 50 件)。

#### 7.5 描画から実機映像への移行ギャップ(render-to-real gap)

**この項は、測定ではなく、出典に書かれた事実と限界の整理です。ER を実機映像で測った結果はこのプロジェクトにはありません。**

- ER の公開評価データは実機や一般の映像で、MuJoCo の描画ではない(`ENHANCEMENT.md` の「この構想での読み方」)。公開値(`docs/spec/phase7-embodied-reasoning.md` 4.8.1): 成功検出 87.7(画像)/ 82.4(動画)、進捗 57.4 %、時刻特定 91.3 % で平均絶対距離 0.96 s。このコーパスでの測定値は outcome_binary 0.620(定義と母集団が違うため直接比較はできない)、progress 0.330、moment_mp4 の MAE 0.737 s(同、指標の定義が異なる)。**公開値と本測定値は比較可能な設計になっていない**(タスク、データ、採点の定義が異なる)。
- 逆方向の限界: 本測定は単純な形状、一様な材質、320 x 240、5 種の照明の描画で行った。ここでの誤り率が実機の画像に移るとは限らない(`ENHANCEMENT.md` の「限界」)。実機検証には小さな人手のラベル付き実機集が要る、とされており、その計画(B-75)は Phase 9 候補で、実機データの取り込みはドキュメントスキーマの変更を伴うため Phase 7 の範囲外。
- **描画に由来する artefact が ER の成績を動かした実例(測定)**: rangefinder の光線(B-91、franka の point_all 0.816 対 ur5e 0.996)、`push_slide` の目標位置が描画されない(B-88)、三人称カメラが対象を失う(render_issue の 13 件)、K2 で対象が不可視(38 件)。**解釈(出典の事実を要約した整理で、出典自身の結論ではありません)**: これらは「描画が現実より単純」という問題とは別の、シミュレータ固有の物が映る・見せるべき物が映らないという問題で、実機映像で出る問題とは性質が違うと考えられる。実機で何が起きるかはこのプロジェクトのデータからは言えない。
- 実機への含意(出典から言える範囲): ER の信頼ポリシーは**シミュレーション描画の `erb-v1` partition にだけ有効**(A-53)。実機映像に拡張するには、同じ手順で新たな partition と較正が要る。

---

### 8. 確立されていないこと / 妥当性への脅威

1. **run 間分散は未測定。** 各 item は 1 回だけ。すべての区間はエピソードの標本抽出だけを反映し、モデルの非決定性を含まない(`calibration.md` 0 節)。
2. **ablation が 1 つもない。** thinking low 対 high(基本 run は「無し」でなく low)、640 x 480、code_execution、2 視点、repeat、batch。したがって弱い能力(outcome、時刻、progress、boxes)が、より高い thinking・解像度・視点で改善するかどうかは分からない(A-56 項目 8)。
3. **1 つの preview モデルの 1 つの served version。** ER は preview で、旧版は 4〜7 か月で停止した実績がある(D-1)。信頼ポリシーはこの partition だけに有効。
4. **サンプルとセルの数。** 200 エピソード、層は 20〜49 エピソード、約 400 セルを見ており補正なし。`point_named` の `robot=franka_panda` は閾値を 0.0019 超えただけ。一部の「良い」セルは偶然の可能性がある。`hard_filter` は 200 エピソードでは到達不能(28 の層は 0.879 を超えられず、全体で約 197/200 が必要)。
5. **事後の規則と自明解。** R2、R4、R6、定数の選択は結果を見てから。評価者自身が「定数は事後に選んだ」と注記している。事前登録された確証的な仮説検定ではない。
6. **ground truth の限界。** 物理の「真」は monitor と保存済みの配列で、その monitor 自体が T1 で誤っていると示された(B-85)。ラベルの出所と監査される側が同じ monitor を共有する。`task_success` はゴール述語の充足を意味しない(失敗のうち 84/480 = 17.5 % がゴール述語が真で終わる、A-8。監査の 259 件では 51 件)ので、ER の「success」の一部は ER の誤りではなくラベル方針の帰結。B-85 の relabel が決まると outcome 系の測定値は旧ラベルに対する測定になる(再採点は保存済みの記録だけで可能、API は不要)。
7. **boxes は ER の位置特定を直接測っていない。** ラベルの遵守と truth の構成(robot と table_top)を測る面が大きい。事後再採点は探索的で、クラスタ区間を出していない。
8. **プロンプト設計の影響。** 「Point to the {shape}」は役割・色を持たないため、point_named、trajectory の start_on_object、cluttered_pick の弱さは曖昧さの影響を含む。プロンプトを直すのは新 partition・有料 run で、ユーザー判断。
9. **選択効果。** progress の ambiguous カットは outcome ごとに 0 %、6 %、16 %、41 %、63 %(A-2)で、outcome 間で progress を比較できない。completion は成功エピソードのみ、failure_time は特定の失敗モードのみ。
10. **ローカル baseline の限界。** 1 モデル・1 プロトコル・貪欲、実効出力上限が options hash に記録されない、392 の失敗に生テキストがない。「ローカルで十分」の否定にも肯定にも使えない。
11. **監査の限界。** 規則は目視後に改訂された。121 行は未目視。分類は 1 人による。オーケストレーターのスポットチェックは部分的。選択層は「疑わしい」ことを理由に選んだので、7 %/15 % の精度は他の選択には一般化できない。
12. **KeyFrame の取り方。** 2 fps、320 x 240、1 視点。K1 の接触フレームでは gripper が対象を隠す可能性があり、除外件数は報告に出る(対象が 30 画素未満の件数は 600 エピソード中 3、`log-phase-7-2.md`)。
13. **render-to-real。** 7.5 節のとおり未測定。
14. **レポートのダイジェストの扱い。** 保存済みの `report.json` のダイジェストは `b150bc29...`。その後、報告書生成が「サンプル + 反事実ホスト」だけを採点するよう修正され(監査の 176 エピソードが基本 run の記録に混ざるため。2026-12-22)、信頼ポリシーを読み込むようになったため、現行コードの再生成ダイジェストは `bbf33a2e66b8e8b23a3f7631c1fabe239d46ff92ef45cc781fc31fa6ea1d74aa`(差は 2 つの値だけ: `failed_episodes_goal_true_at_end` 41 → 31 と `trust.policy_conflicts` null → 空リスト)。受理(D-086)により基準は「ポリシー付き」のダイジェストだが、古い `report.json` の削除にユーザーの承認が要るため、確認できた範囲では未実施(`handoff.md`)。

---

### 9. 学んだこと(プロセスを含む)

**設計と計測**

- **自明な解を先に置く。** ヘッドラインの数値だけでは outcome_binary(0.620 が 0.790 より下)や progress(0.330 が 0.323)の意味が分からない。自明解との比較と、定数に近いローカル baseline の両側から同じ結論が出たことで、R2 の拒否権の根拠が強くなった。一方、自明解の定数は事後に選んだもので、ADR-0023 A-51(決定 3)は「事前登録された定数は存在せず、有意義な合格は事前登録された定数に対する合格だけ」と記録している。次の再測定で定数を先に固定するかどうかは未決。
- **機械的な tier 規則だけではゲームされる。** baseline が「常に success」で `outcome=success` 層(ラベルで定義された層)に `pseudo_label` を得た。層の次元の制限(R4)と no-skill 分離(R6)が必要になった。
- **自明解と 1 つの指標が見落とす構造。** boxes はラベル遵守、failure_time は「早く何か答える」指標、point_all は散布で床が高い。単一の指標は、能力そのものと採点の artefact を分けない。報告書に補助指標(point_all の recall、boxes のラベル非依存の位置指標、定数に対する skill score)を併記する案が評価者から出ている(`calibration.md` 7 節の項目 2、`calibration-baseline.md` 6 節の項目 3)。これは提案で、採用は決まっていない。
- **設計と閾値の事前固定はあったが、確証的な事前登録ではなかった。** Phase 8 の最終評価は事前登録(CLAUDE.md の状態行の記述)だったのに対し、Phase 7 の ER-Sim-Bench は「凍結した設計・tier 閾値 + 結果後の規則追加(R2、R4、R6)」だった(2.2 節)。信頼ポリシーの導出は機械的で再現可能(生成スクリプトが `n` と `successes` だけを読む)だが、規則自体は結果を見てから決まっている。

**ガード・予算・レビュー**

- **ガードは働いたが、見積もりは外れた。** パイロットで 1 フレームが 1,075 トークン(推定 258)と判明し、パイロットは見積もり $0.9661 に対して $1.6439。max-usd の停止が効き、残りの再開にはユーザーの承認を取った(D-082)。見積もり係数は実測で置き換えられ(`tokens.yaml`)、本番(A6)の支出は $38.8232 で見積もり $42.4763 以下に収まった。
- **コードレビュー(P7-RV1、RV2)が有料 run の前に重大な欠陥を見つけた。** RV1: 重大 1 件、軽微 7 件、nit 3 件。重大は、batch の取り込みが予期しないキーを課金し、何もキャッシュせず予約を解除するため、再開すると有料の回答を失うこと。`er_store` の衛生チェックの誤検出で有料の回答が失われる可能性(例: 'the monkey: grasps'、'3 /4 of the frame' が秘密・パスらしい文字列と誤判定されることを再現)。2 回目の修正サイクルで、キーの部分重複の取り込みでも有料回答が失われる重大 1 件が残っていたことを再レビューが示し、修正された(30/32 のミュータント撃破)。RV2: 重大 1 件は、第 1 の ER 記録で既存コーパスの lake フィンガープリントが変わり G7-8 の「変更なし」が破れること(`er` と `er_frames` を無視する修正)。
- **有料 run の失敗が課金前に止まった例。** `er-v` ジャッジの最初の実行は `ConfigMismatchError` で 0 リクエスト・0 ledger 行のまま停止(debugger が judge 経路だけに限定して直した。bench と audit の経路は閉じたまま)。
- **有料 run 後の発見。** 監査の記録が基本 run と同じ partition に入るため、基本 run の報告を現在の lake から再生成すると 431 エピソード(保存済みは 255)を採点してしまい、固定したダイジェストが再現しなくなる。修正して回帰テストを追加(2026-12-22)。
- **診断が覆った例。** Franka の黄色い線は当初 `table_top` への誤爆と記録され、後に描画された光線と判明した。診断は消去法で、フラグをオフにした描画は未確認のまま。「分かった」と書く前に、確認方法を明記する必要がある。
- **失敗した項目の生テキストを残さなかったため、baseline の失敗の原因を分離できない。** 失敗項目の `response_text` と usage を lake に保存すること(ゼロ円の変更)が提案されている。options hash に実効出力上限を含めることも提案されている(A-56)。
- **テスト環境の落とし穴。** B-90 は、バックグラウンド起動で継承された `SIG_IGN` が原因の、全体テストでのみ起きるタイムアウトだった。(要約: 全体実行でだけ落ちるテストの原因が、テスト対象のコードではなく起動環境にあった例)。
- **エージェントが範囲外の整形を実行した(軽微)。** 一度、スコープ外の ruff の整形が走った(import の整列のみ)。最後の全体ゲートで吸収された。

**お金と時間が掛かったもの**

- 基本 run $38.82 + パイロット $1.64 = 約 $40.47。監査 $9.15。ER-Sim-Bench と監査を合わせて約 $49.62(ledger の記録、`log-phase-7-4.md`、D-087 の時点)。Phase 7 全体の ledger は別 Part の範囲(`handoff.md` は usage 行の合計 $112.68、`decisions-3.md` D-101 は E5c の後で $116.9368)。
- ローカル baseline の実行時間は約 1.5〜2 時間と見積もり(D-084)。実測の実行時間は `(不明: 出典に記載なし)`。ER の基本 run の所要時間も `(不明: 出典に記載なし)`(ledger の時刻はパイロットの有料呼び出しが 2026-12-20T00:41:22Z から 00:51:33Z の間であることだけを示す、`numbers.json`)。
- ER の推論時の遅延(レイテンシ)は lake の記録に残っていない(`ERRecordItem` に latency フィールドがない、`numbers.json`)。

---

### 出典インデックス

この文書の数値と記述は、次のファイルから読んだものです(リポジトリのルートからの相対パス)。

- `data/reports/p7/er-bench/gemini-robotics-er-2-preview__erb-v1__acd6c44b/report.md`(ヘッドライン、層別表、Trust 表、Diagnostics)
- `data/reports/p7/er-bench/mlx-community-qwen2-vl-2b-instruct-4bit-r01af461c__erb-v1__acd6c44b/report.md`(未読。存在を確認しただけで、baseline の数値はすべて `calibration-baseline.md` 経由)
- `data/reports/p7/calibration/calibration.md`(ER 基本 run の較正と信頼ポリシー案)
- `data/reports/p7/calibration/calibration-baseline.md`(ローカル baseline との比較)
- `data/reports/p7/pilot/numbers.json`(パイロットのトークンと費用)
- `data/reports/p7/baseline/README.md`(Phase 7 の回帰ベースラインで、ER のローカル baseline ではない。G7-8 のためのダイジェスト集。本文では「ER の baseline」と混同しないよう言及のみ)
- `data/reports/p7/er-audit/gemini-robotics-er-2-preview__erb-v1__acd6c44b/summary.json`
- `data/reports/p7/er-audit/triage/triage.md`、`final_tables.md`、`extra.md`、`issues.md`、`derived/rates.md`
- `data/reports/p7/er-audit/triage/b85-sizing/b85-sizing.md`
- `configs/pipeline/er/trust_policy.yaml`(冒頭のコメントと件数の記述)
- `docs/spec/phase7-embodied-reasoning.md`(4.8 節)
- `docs/decisions/0023-embodied-reasoning-er2.md`(D-1、D-3、D-4、D-6、D-9、D-10、D-13、A-1、A-2、A-8、A-11、A-12、A-50〜A-58)
- `docs/phase7-embodied-reasoning.md`(利用者向けの Phase 7 ガイド。コマンドの正本としての参照のみ。この文書には書かない)
- `ENHANCEMENT.md`(公開評価値と限界の記述)
- `CLAUDE.md`(状態行、2.2 節の API 規則、9.3 節)
- `docs/plans/decisions-2.md`(D-071、D-078〜D-088、D-090、D-093)、`docs/plans/decisions-3.md`(D-101)
- `docs/plans/backlog-2.md`(B-85〜B-91)
- `docs/plans/log-phase-7-2.md`、`docs/plans/log-phase-7-4.md`
- `docs/plans/tasks-phase-7.md`(行 P7-A6、P7-A8、P7-A9、P7-C2、P7-C3)
- `docs/plans/handoff.md`


---

# 第2部: Tier 2 judge、media query、ER captions、agent 実験、コストと承認

作成日: 2026-12-23。対象読者: プロジェクトオーナー。この文書は doc-writer が既存の報告書・ADR・ログ・台帳から書き起こしたもので、新しい測定も設計判断も含みません。数値はすべて出典ファイルから転記しており、表の直前または直後に出典ファイルを書いています。出典に無い値は `(不明: 出典に記載なし)` と書きます。解釈は「解釈」と明記します。

第1部(ER-Sim-Bench の base run、calibration、trust policy、annotation audit)は別の書き手による文書で、ここでは扱いません。必要な箇所でだけ一行で参照します(`data/reports/p7/calibration/calibration.md`)。

表記: ER = Gemini Robotics ER 2 (`gemini-robotics-er-2-preview`)。7B = ADR-0011 の local judge(Qwen2.5-7B-Instruct)。Coder = Qwen2.5-Coder-7B-Instruct-4bit(K2 の local text judge、ADR-0011 の judge ではない)。QWK = quadratic weighted kappa。パスは Markdown リンクにせずコードスパンで書いています(`data/` は git 管理外のため)。

### 1. 本部の要約

- **judge の一致(er-v 対 7B)**: 500 ペアの overlap study で QWK は -0.065 [-0.171, 0.049](query-cluster bootstrap)。独立な評価者と区別できません。exact agreement は 0.280 で、常に grade 3 と答える定数(0.398)より低い値でした。
- **facts を与えた judge(er-vf)**: QWK 0.198 [0.060, 0.339]、gate AUC 0.878 [0.828, 0.919] ですが、gate は er-vf に見せた facts そのものから作られているので循環しており、品質の検証にはなりません。57%(286/500)に grade 4 を付ける甘い judge でもあります。
- **visual-v1 pilot(er-v, 450 ペア)**: gate AUC 0.586 [0.515, 0.658]。事前に提案された go 基準(下限 > 0.65)は満たされず、残り 4,050 ペア(pilot 単価で約 $65.00)は実行していません。visual query に対する ER judge の妥当な参照基準は、現時点で存在しません。
- **media query(D3, 60 件)**: 回答したときの robot_model 正答率 0.911、shape 0.746、task_type 0.373。outcome と failure_kind は 60 件すべて `unknown`(棄権)でした。`all_soft` は現行の plain retrieval より有意に悪く(class precision@10 の差 -0.1083 [-0.1784, -0.0367])、`media_parse.*` の trust 行は追加せず、全 capability が `audit_only` のままです。
- **ER captions**: pilot K2a は 60 件中 9 件(15.0%)却下(上限 50%)。full run K2b は 2,823 件を検査して 2,308 件を採用、515 件(18.2%)を却下。overlay index `bench-diverse-er` は構築済みで、serving には使っていません。
- **K2 比較(caption overlay 対 base)**: Coder の NDCG@10 で overlay マイナス base は +0.0173 [+0.0040, +0.0305] でしたが、judge がほぼ定数(grade 3 が 87.4%、grade 4 は 0 件、ER との QWK 0.07)であるため、判定は **INCONCLUSIVE**(D-097、ADR A-68 項目 6)です。caption の視覚的な品質は未測定です。
- **agent pilot(E5a, 6 ペア)**: 51 turn、失敗 0、invalid-call 率 0.0%(上限 30%)、$0.7443(見積 $1.5346)。成功率は事前登録の no-peeking 規則により読んでいません。
- **E5b(100 ペアの agent 実験)は実行していません**。2026-12-23 にユーザーが見送りました(D-101)。D-093 の承認は記録に残りますが、再度ユーザーの go が必要です。結果は一つもありません。
- **E5c(ER plan stage)は 2026-12-23 に実行**: 400 slot、800 call(すべて ok)、286 件採用 / 114 件却下(outside_workspace 99、ik_unreachable 14、path_blocked 1)、cluttered_pick は 100 件中 27 件のみ採用、費用 $4.2565。corpus `bench-erplan` は未構築で、採用された plan が物理的に成功するかは未測定です。
- **費用と board**: ledger の usage 行合計は $116.9368(上限 $150、残り $33.06)。Phase 7 の board は 72 行中 66 行が DONE、`P7-E5` が DOING、`P7-E6`、`P7-EV`、`P7-DOC`、`P7-RPT` と G7 が TODO です。G7 は宣言されていません。

### 2. 方法と設計(workstream ごと)

#### 2.1 Tier 2 video-seeing judge(workstream B)

出典: `docs/decisions/0023-embodied-reasoning-er2.md` D-8、A-4、A-5、`data/reports/p7/judge/judge-overlap.md`、`data/reports/p7/judge/judge-part2.md`、`data/reports/p7/queries/visual-v1/README.md`。

**variant**: `er-v`(prompt `er-v-v1`)は query と、候補 segment の 6 枚のラベル付き keyframe(`third_person_cam`、320x240、event-first 規則)だけを受け取ります。physics fact も caption も見せないので、視覚的関連性については Tier 1 と情報が独立です。`er-vf`(prompt `er-vf-v2`、`er-vf-v1` は未使用のまま廃止)はこれに ADR-0011 v2s の事実記述を追加し、「facts は測定された ground truth で、frame と食い違えば facts を信じる」という規則を持ちます。どちらも grade 0 から 4(v2s の anchor そのまま)と、10 語以内の rationale を返します。

**query set**:
- overlap study: Tier 2 qrels v3 の rendered 677 ペアから 500 ペアを抽出(grade 別配分は largest remainder で 91/14/105/199/91)。114 query(EN 60、JA 54)、43 episode。7B の grade は既存 partition から読むので新しい 7B call は不要です。
- `visual-v1`: 評価者(language model)が手書きした 150 query(EN 75、JA 75)。query ごとに 30 segment の pool(RRF の `rrf_video` 12 件 + `rrf_no_video` 8 件を 20 件に補完 + 意図的 hard negative 10 件)、合計 4,500 行。`intended_gates` は hard negative の選択にだけ使い、judge には見せません。hard negative は手選びではなく seed 付き規則(seed tag 9)で選んだ点が D-8 からの逸脱として記録されています。最初の retrieval で rendered 候補が 20 件未満だった 27 query は、gate の意図を保ったまま書き直しました。

**統計**: QWK は 2次の重み `w_ij=(i-j)^2/16`(grade 0 から 4)。gate AUC は ADR-0011 と `ab_analyze.py` の定義で、judge の grade を「その query の意図 gate が一つも破られていない」ことのスコアとして見た AUC です。bootstrap は cluster 単位(query を主、episode を保守的な副)、B = 2,000、seed 20261221。permutation null(2,000 回)も付けています。

**成功基準**: D-8 は analyses を列挙するだけで、合否の閾値は定めていません。`judge-overlap.md` 第7節が「visual-v1 の残りに進む go 基準」として、ER の gate AUC の下限が 0.65 を超え、かつ同じペアでの 7B の AUC を上回ることを**提案**しました(評価者の提案であり、リポジトリの規則ではないと明記されています)。ユーザーがこの基準を pilot の前に正式に採用したかどうかは `(不明: 出典に記載なし)` です。なお、judge は A-50 から A-58 の trust policy に capability 行を持たないため、結果によらず label source としては使えません。

**固定された運用上の制限**: closed gate set(`qrels/v1` から `v5`)は再採点しない、ranker は学習しない、counted look は行わない(B-76)。

#### 2.2 media query 評価(D3)

出典: ADR-0023 D-9、D-11、A-59 から A-66、`data/reports/p7/media/analysis.md`、同 `report.md`。

`bench-diverse` の rendered 600 episode から 60 件を seed 7001、tag 13 で抽出し、robot 30/30、outcome 30/30、shape 各 12 の equal allocation としました。クエリは 1 枚の画像(`third_person`、episode の 0.5 地点、320x240)で、prompt は `media-parse-v1`、model は ER です。ER の parse を physics ground truth で採点し、さらに parse を plan に写像して SigLIP2 の cached vector で leave-one-out の end-to-end(k = 10、元 episode は候補から除外)を評価します。比較対象の policy は `current`(受理済み trust policy、すなわち plain SigLIP2 retrieval と同じ safe plan)、仮想的な `all_soft`、`all_hard` です。

**成功基準**: D-9 の閾値(hard_filter は Wilson 95% 下限 >= 0.95、pseudo_label >= 0.85、soft_boost >= 0.80、`min_n` = 20)、R2(point estimate が最良の定数以下、または McNemar p >= 0.05 なら付与しない)、R4(付与できるのは scenario / shape / robot の層だけ)、最悪層で全体 tier を制限する default rule。さらに A-64 末尾は、付与には「どの end-to-end policy も `current` より有意に悪くない」ことを求めています。遅延は report-only の目標(p95 < 15 s)です。

#### 2.3 ER captions(workstream K)

出典: ADR-0023 A-23、A-25、A-39、A-43、A-67、A-68、`data/reports/p7/k2/README.md`、`data/reports/p7/k2/analysis/report.md`。

**生成**: `bench-diverse` の rendered `event_phase` segment を対象に、ER が 6 枚の keyframe と ADR-0004 の fact 注入 prompt(`er-cap-v1`、thinking `low`、出力上限 1,024 token)から英語 caption を書きます。応答は lake record に保存します。**overlay**: API を呼ばない別手順で、保存済み caption を ADR-0004 の post-check(R1 から R9、Q0 から Q5)にかけ、通ったものだけを template caption の後ろに追記して新しい index 名 `bench-diverse-er` に入れます(text embedding はローカルで再計算)。`annotation.json`、lake、base index、manifest schema は書き換えません。

**事前登録された gate**: pilot K2a(60 segment、tag 12)の post-check 却下率が 50% を超えたら full run は要求しません(A-23、分母は ok + failed、A-39)。

**K2 比較の設計**: 元の A-23 は「`er-v` の qrels と 7B の qrels の 2 つの label view で NDCG@10 を比べ、er-v が正かつ 7B が非負のときだけ『改善』と呼ぶ」でした。ところが固定の 7B judge の重みがこのマシンの HF cache に無く(再取得はユーザー承認が必要)、ユーザーが D-097 で Coder を「cross-check judge」に使うと決めました(A-67)。設計(A-68):
- `visual-v1` の 150 query について base と overlay のそれぞれ top 10 を取り、和集合を 1 回だけ judge します(2,249 ペア)。
- Coder は physics facts と **template caption** だけを見ます(ER caption は決して見ない。frame も見ない)。
- 指標は NDCG@10(gain 2^g-1、未 judge は grade 0)で、EN/JA twin を 1 cluster とする cluster bootstrap(B = 2,000、seed 20261223)。
- 妥当性チェック: (a) 定数 grade との比較、(b) ER `er-v` との共有ペアでの QWK と exact agreement、(c) 再実行の決定性、(d) 言語別分布。
- A-68 項目 6: 区間が 0 を含む、または Coder が (a) に失敗したら「証拠なし」として報告し、結果とは呼びません。

#### 2.4 agent 実験(E1 と E2)

出典: ADR-0023 A-21、A-22、A-25、`docs/plans/decisions-3.md` D-101。

**E1(E5a と E5b)**: 同じ fresh シーン上で、(S) スクリプト化 controller、(N) ツール無し ER agent、(T) 4 つの read-only ツール付き ER agent(`search_past_cases`、`similar_to_current`、`outcome_stats`、`get_episode_facts`)を比べる対応あり実験です。N = 100 ペア、最大 3 attempt、12 turn、6 tool call。主指標は `final_success`(sealed な physics outcome)で、`Delta = P(success|T) - P(success|N)` を exact McNemar と bootstrap(2,000、`SeedSequence(7001, spawn_key=(7, 101))`)で推定します。power は discordant share 0.30 のとき 15 ポイント差で約 0.78、10 ポイント差で約 0.45 と明記され、最小効果は要求されません。リーク対策 6 項目と事後監査があり、`er agent status` は費用・call 数・無効率・進捗しか出さず、全ペア完了か停止規則が発動するまで成功率の計算を拒否します(no effect peeking)。pilot は 100 ペアの最初の 6 ペアで、mechanics だけを見ます。pilot の合格条件は invalid-call 率 30% 以下かつペア当たり費用が見積の 1.5 倍以下でした(A-25)。

**E2(E5c)**: ER が trajectory と named point を返し、決定論的コードが depth から 3D に持ち上げて 5 つの blocking check(step 数、depth 妥当性、workspace box と面の高さ帯、IK 到達性、静的な経路クリアランス)をかけ、通った plan だけを controller `er_planned` が実行します。corpus は `bench-erplan`(seed 7101、候補 400 slot = 4 scenario x 100、`bin_place`、`shelf_place`、`stack`、`cluttered_pick`)。plan stage は slot を scenario round robin で巡り、採用 300 件で止まる設計でした(A-22、順序は A-30)。期待費用は 800 call で約 $4.32、上限 $5.4。physics の成功は他の corpus と同じ `OutcomeMonitor` で測り、ER も plan check も成否を判定しません。

### 3. 結果

#### 3.1 Tier 2 judge

##### 3.1.1 overlap study: er-v 対 7B(500 ペア)

出典: `data/reports/p7/judge/judge-overlap.md` 第2節(`derived/stats.json`)。

| 部分集合 | n | QWK | 95% CI(query cluster) | exact | within 1 | MAE | 平均 ER / 7B |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| 全体 | 500 | -0.065 | [-0.171, 0.049] | 0.280 | 0.660 | 1.254 | 2.68 / 2.37 |
| EN | 240 | 0.029 | [-0.120, 0.179] | 0.346 | 0.729 | 1.000 | 2.65 / 2.81 |
| JA | 260 | -0.101 | [-0.238, 0.040] | 0.219 | 0.596 | 1.488 | 2.71 / 1.97 |
| scene_discovery | 238 | -0.114 | [-0.238, 0.038] | 0.248 | 0.613 | 1.319 | 2.68 / 2.65 |
| sensor_anomaly_debug | 143 | 0.093 | [-0.060, 0.247] | 0.364 | 0.783 | 0.937 | 2.72 / 2.54 |
| sim_config_match | 67 | -0.128 | [-0.212, 0.195] | 0.328 | 0.761 | 1.060 | 2.61 / 2.15 |
| training_data_mining | 52 | -0.094 | [-0.319, 0.033] | 0.135 | 0.404 | 2.077 | 2.67 / 0.90 |

episode cluster の区間は全体で [-0.169, 0.027]。permutation null は QWK 平均 -0.001、97.5 パーセンタイル 0.076 で、観測値 -0.065 は null の内側です。定数 3 を 7B の grade の予測とすると exact 0.398、MAE 0.994、within-1 0.790 で、ER はこの 3 指標で定数より悪い値でした。grade 分布(同ファイル 2.2): ER は 2/48/149/210/91、7B は 91/14/105/199/91。ER は grade 0 をほとんど使いません。7B は 91 個の 0 のうち 78 個を日本語 query に付けています(ADR-0011 の既知の日本語の弱さ)。`|ER - 7B| >= 2` は 500 ペア中 170 ペア(34%)です。

gate AUC(同ファイル第3節):

| 集合 | n(充足 / 違反) | ER er-v | 7B | ER 引く 7B [95%, query] |
| :--- | :--- | :--- | :--- | :--- |
| 全 500 | 500(342 / 158) | 0.569 [0.487, 0.642] | 0.651 [0.546, 0.751] | -0.083 [-0.229, 0.059] |
| EN | 240(167 / 73) | 0.544 [0.447, 0.633] | 0.746 [0.633, 0.844] | -0.202 [-0.351, -0.042] |
| JA | 260(175 / 85) | 0.591 [0.457, 0.696] | 0.580 [0.412, 0.741] | 0.011 [-0.233, 0.225] |

全体の差は 0 を含み、区間が 0 を除外するのは EN だけです(episode cluster でも [-0.329, -0.065])。サブグループ(sim_config_match、training_data_mining)はクラスの片側のペア数が少なく解釈できないと同ファイルは述べています。

**frame review(解釈、評価者 1 名 = language model)**: 不一致を seed 付きで 14 + 14 ペア抽出し、28 枚中 23 枚を見ました。7B が正しい/より近い 12、ER が正しい/より近い 8、判定不能 3。母集団の比率ではありません。同ファイルのパターン解釈は、ER は視覚的な関係(形・色、timeout まで腕が静止、物体の押し落とし、把持の瞬間)では正しく、physics event や parameter(slip、衝突、force spike、摩擦、質量)では見えない、7B は facts を読むのでそれらで正しいが視覚的な要件で明らかな誤りもする、というものです。

##### 3.1.2 er-vf 対 er-v 対 7B(同じ 500 ペア)

出典: `data/reports/p7/judge/judge-part2.md` 第1節。

| 指標 | er-v | er-vf | 差(er-vf マイナス er-v、対応あり) |
| :--- | :--- | :--- | :--- |
| QWK(対 7B) | -0.065 [-0.171, 0.049] | 0.198 [0.060, 0.339] | +0.263 [0.114, 0.409] |
| exact(対 7B) | 0.280 | 0.224 | -0.056 [-0.133, 0.024] |
| within 1 | 0.660 | 0.646 | -0.014(bootstrap 無し) |
| MAE | 1.254 | 1.290 | +0.036 [-0.154, 0.208] |
| 平均 grade(7B は 2.37) | 2.68 | 3.188 | +0.508 |
| gate AUC | 0.569 [0.487, 0.642] | 0.878 [0.828, 0.919] | +0.309 [0.228, 0.388] |

7B の gate AUC は 0.651 で、er-vf マイナス 7B は +0.227 [0.118, 0.334]。grade 分布は er-vf が 5/17/143/49/286 で、57.2% が grade 4 です。er-vf も定数 3(exact 0.398、within-1 0.790、MAE 0.994)より exact・within-1・MAE が悪く、7B との permutation null は QWK 平均 -0.001([-0.069, 0.068])です。言語別では QWK が EN 0.374 [0.194, 0.534]、JA 0.130 [-0.035, 0.304]、sensor_anomaly_debug では 0.027 [-0.113, 0.194] で、改善は 7B が弱い JA と scene_discovery に集中し、sensor_anomaly_debug には現れません。

16 枚の frame review(最大シフトの選択、母集団比率ではない): er-vf が physics と gate に整合 15、判定不能 1、er-v が正しいもの 0。うち 6 件は「facts は確認するが frame には映らない」ケースです。

**解釈**: er-vf の gate AUC は、gate が er-vf に渡した facts そのものから作られているため循環しています。公平な比較は er-vf 対 7B(両者とも facts を読む)で、そこでは er-vf が facts をより正確に読む(outcome、failure mode、parameter 要件で顕著)ことしか示されず、「ER の方が視覚的に多くを見る」ことは示されません。facts だけの variant は存在せず、facts と frame の寄与は分離できません。

##### 3.1.3 visual-v1 pilot(er-v、450 ペア)

出典: `data/reports/p7/judge/judge-part2.md` 第2節。pilot は 145 query(EN 72、JA 73)、290 episode、`rrf_video` 218、`rrf_no_video` 82、`hard_negative` 150(pool 比率に比例)。gate には `gate_meta.gate_results` の機械的に確認できる項目(scenario、shape、outcome、failure_mode、robot、style、lighting、obstacles、distractors_min、entities_all)を使いました。`relation` タグ(転倒、滑走、障害物への衝突など)は確認不能のため無視されます。

grade 分布(同ファイル 2.2):

| 部分集合 | n | grade 0 / 1 / 2 / 3 / 4 | 平均 | grade 3 以上の割合 |
| :--- | ---: | :--- | ---: | ---: |
| 全体 | 450 | 68 / 172 / 128 / 22 / 60 | 1.631 | 0.182 |
| rrf_video | 218 | 30 / 77 / 66 / 13 / 32 | 1.725 | 0.206 |
| rrf_no_video | 82 | 2 / 31 / 30 / 5 / 14 | 1.976 | 0.232 |
| hard_negative | 150 | 36 / 64 / 32 / 4 / 14 | 1.307 | 0.120 |
| gate 充足 | 89 | 7 / 32 / 26 / 9 / 15 | 1.921 | 0.270 |
| gate 違反 | 361 | 61 / 140 / 102 / 13 / 45 | 1.560 | 0.161 |

gate AUC(同ファイル 2.3):

| 部分集合 | n(充足 / 違反) | AUC | 95%(query) | 95%(episode) |
| :--- | :--- | ---: | :--- | :--- |
| 全 450 | 450(89 / 361) | 0.586 | [0.515, 0.658] | [0.519, 0.648] |
| RRF 行のみ | 300(89 / 211) | 0.541 | [0.459, 0.619] | [0.469, 0.616] |
| `rrf_video` | 218(61 / 157) | 0.570 | [0.476, 0.666] | [0.494, 0.653] |
| `rrf_no_video` | 82(28 / 54) | 0.456 | [0.316, 0.605] | [0.310, 0.608] |

**ベースライン**: 「hard negative かどうか」だけを知るスコア(judge の持たない情報)の AUC は 0.708 [0.688, 0.730] で、er-v マイナスこのスコアは -0.122 [-0.200, -0.046]。つまり pooled の er-v AUC は pool 構成だけで得られる値を下回ります。retrieval rank(RRF 行のみ)の AUC は 0.519 [0.445, 0.591] です。

**go 基準の前半(下限 > 0.65 かつ 7B 超え)は満たされません**: 点推定 0.586、下限 0.515(query)と 0.519(episode)で、bootstrap の 4.2%(query)と 2.5%(episode)だけが 0.65 を超えます。後半は **7B が visual-v1 を一度も judge していない**ため評価不能です(7B の partition は P3 の query id だけを含みます)。judge-part2 は、10 倍の 4,500 ペアでも区間幅は約 1/3(約 ±0.02、1/sqrt(10) スケーリングによる外挿であり測定ではない)にしかならず 0.65 には届かない、と述べています。

**frame check(解釈、10 ペア、評価者 1 名)**: gate は満たすが ER が 0 か 1 を付けた 5 ペアは、いずれも frame から ER の低評価が妥当でした(2 秒 window に要求された関係が映っていない)。ER が 3 か 4 を付けた hard negative 5 ペアのうち 3 件は proxy gate の artefact(frame は text に合う)、1 件は ER の誤り、1 件は境界です。結論は「pilot の gate AUC は er-v のできを過小評価しうるが、er-v が良い judge だとも示せない。visual-v1 に対する er-v の妥当な参照基準が存在しない」です。

#### 3.2 media query 評価(D3)

出典: `data/reports/p7/media/gemini-robotics-er-2-preview__media-parse-v1__7c4f67cb/report.md`、`data/reports/p7/media/analysis.md`。60 件すべてが parse 成功(失敗 0)、費用は約 $0.35(ledger、`analysis.md` が brief の数字として記載したもので評価者が再確認したものではない)。

フィールド別(k/60、Wilson 95%、best constant は事後選択のため baseline に有利、McNemar は exact):

| field | parse k/60 [Wilson] | 回答時の正答率(回答数) | best constant | parse のみ / constant のみ(p) |
| :--- | :--- | :--- | :--- | :--- |
| robot_model | 51(0.850)[0.739, 0.919] | 0.911(56) | ur5e 30(0.500) | 22 / 1(5.7e-06) |
| task_type | 22(0.367)[0.256, 0.493] | 0.373(59) | pick_and_place 9(0.150) | 16 / 3(0.0044) |
| shape(parse した shape に target を含む) | 44(0.733)[0.610, 0.829] | 0.746(59) | capsule 12(0.200) | 35 / 3(6.7e-08) |
| environment_part(集合の完全一致) | 39(0.650)[0.524, 0.758] | 0.650(60) | 常に空 26(0.433) | 17 / 4(0.0072) |
| outcome | 0 [0, 0.060] | 回答なし | failure 30(0.500) | 0 / 30(1.9e-09) |
| failure_kind | 0 [0, 0.060] | 回答なし | none 30(0.500) | 0 / 30(1.9e-09) |
| visible_events | 1 | 1 | abstain 0 | 1 / 0(1.0) |
| material(評価者の独自採点、`report.json` には無い) | 12(0.200)[0.118, 0.318] | 0.250(48) | rubber 25(0.417) | 適用外 |

outcome と failure_kind の 0/60 は 60 件すべてが `unknown` と答えたためで、1 枚の中間フレームで outcome を決められないという意味で安全な振る舞いと分析は位置づけています(複数 frame の ER-Sim-Bench でも outcome_binary 0.620)。task_type は `pick_and_place` を 59 件中 29 件で答え(正解は 60 件中 9 件、precision 6/29)、`shelf_place` は 0/8 です。ellipsoid は 12 件中 10 件を sphere と読みました。

信頼度は 0.8(7 件)、0.9(47 件)、0.95(6 件)の 3 値のみで 0.5 未満は無く、各 field の confidence 対正誤の AUC の区間はすべて 0.5 を含みます(robot 0.608 [0.472, 0.817])。confidence は正誤を分けません。遅延は parse の p50 3.58 s、p95 5.06 s、最大 8.87 s、total p95 5.21 s です。

end-to-end(leave-one-out、k = 10、60 episode 上の bootstrap):

| policy | class precision@10 [95%] | 同 class が top 10 に出た数 [Wilson] | 結果なし | `current` との差(対応あり bootstrap) |
| :--- | :--- | :--- | ---: | :--- |
| current | 0.1733 [0.1183, 0.2333] | 30 [0.377, 0.623] | 0 | 基準 |
| all_soft | 0.0650 [0.0233, 0.1150] | 9 [0.081, 0.261] | 0 | -0.1083 [-0.1784, -0.0367] |
| all_hard | 0.1100 [0.0483, 0.1817] | 12 [0.118, 0.318] | 15 | -0.0633 [-0.1533, +0.0333] |
| chance | 0.0092(rendered 600) | | | |

hard filter として「真の source を残すか」は robot_model 51/56(0.911)、shape 44/59(0.746)、environment part 26/32(0.812)、task_type 22/59(0.373)、全 filter 同時で 14/60(0.233)で、安全な hard filter はありません。D-9 の hard_filter 閾値(Wilson 下限 0.95)は 56/56 でも 0.9358、60/60 でも 0.9398 で、この標本サイズでは到達不能です(73/73 か 200 中 197 件以上が必要)。視覚 leg 単独で top 10 の 99.3% が正しい robot を返すため、parse は robot に関して retrieval を上回りません。

**決定(ADR-0023 A-62、proposed、受理は P7 の closing review)**: `media_parse.*` の行は追加せず、8 つの capability はすべて `audit_only`。robot_model の soft_boost を認めない理由は、(1) 51/56 は下限 0.80 に届く最小の件数でナイフエッジ、(2) retrieval が既に 99.3% 正しく伸び代が無い、(3) 誤りは確信度 0.8 から 0.9 の自信ある誤り(Franka の腕が画面外)、(4) 唯一の soft-boost 実測値が負、(5) default row が見る層が `min_n` 未満、の 5 点です。

#### 3.3 ER captions

##### 3.3.1 pilot K2a と full run K2b

出典: `docs/benchmarks.md`(Caption pilot / Caption full run の節)、`docs/plans/log-phase-7-4.md`、`data/reports/p7/k2/README.md`。

| | K2a(pilot) | K2b(full) |
| :--- | :--- | :--- |
| 対象 | 60 segment(59 episode) | 2,902 segment のうち 79 件は frame 無しで skip、新規 call 2,763 件 + pilot 60 件のキャッシュ |
| call | 60、失敗 0 | 2,763、すべて ok、失敗 0 |
| post-check 検査数 | 60 | 2,823(pilot の 60 を含む) |
| 採用 / 却下 | 51 / 9(却下 15.0%、上限 50%) | 2,308 / 515(却下 18.2%) |
| 却下の rule | R2_success_claim 4、R4_drop 1、R8_wrong_object 4 | R2_success_claim 163、R8_wrong_object 322、R4_drop 43、R4_collision 8、R4_slip 2、R6_negated_present 5 |
| 実費 | $0.8235(見積 $0.8626) | $38.6917(ledger の課金額。報告された usage は $38.3436)、見積 $40.1838、上限 $64.0561 |

対象数は出典間で食い違います。設計値(ADR、spec、D-093)は 2,891、`docs/benchmarks.md` の実績は 2,902 で、うち 79 件が frame 無しで skip され、検査数は 2,823 です。K2b の rule 件数の合計は 543 で却下 515 件より多く、1 つの caption が複数の rule に抵触する場合があります(`docs/benchmarks.md` の推論)。所要時間は約 3.7 時間(10:41Z から約 14:20Z)、毎分約 12 call で、batch は使っていません。overlay の identity は `data/reports/p7/k2/README.md` の Pins にあります(partition `gemini-robotics-er-2-preview__er-cap-v1__53d2c5cc`、`text_reembedded: true`、採用 2,308、hard-rejected 515)。

overlay index `bench-diverse-er` の docs テーブルは 145,226 行で base の 142,918 行より多いですが、再投入された 2,308 件の旧行が残るためです。rendered な distinct segment id は両 index で 14,497 件で同一です(同 README)。

##### 3.3.2 K2 比較: overlay 対 base(Coder judge、`visual-v1` 150 query)

出典: `data/reports/p7/k2/analysis/report.md`、`tables.md`、`data/reports/p7/k2/README.md`。

top 10 の位置変化: 1,500 位置中 1,151 が異なる。順序まで同一の query は 19、集合が同一の query は 23(127 query で集合が異なる)。base のみのペア 749、overlay のみ 749、両方 751(和集合 2,249)。

NDCG@10(gain 2^g-1、未 judge は 0、`tables.md` T1):

| 部分集合 | n | base | overlay | overlay マイナス base | 95% CI | overlay 良 / base 良 / 同 |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 全体(EN/JA twin cluster、主) | 150 | 0.9096 | 0.9269 | +0.0173 | [+0.0040, +0.0305] | 36 / 15 / 99 |
| 全体(query 単位) | 150 | | | +0.0173 | [+0.0027, +0.0319] | |
| 全体(scenario 8 cluster) | 150 | | | +0.0173 | [+0.0079, +0.0262] | |
| EN | 75 | 0.9114 | 0.9414 | +0.0301 | [+0.0090, +0.0514] | 21 / 5 / 49 |
| JA | 75 | 0.9078 | 0.9123 | +0.0045 | [-0.0163, +0.0232] | 15 / 10 / 50 |

符号検定 p = 0.0046(36 対 15)。gain の感度(同 5 節): 線形 +0.0135 [+0.0023, +0.0245]、2 値(grade >= 3 を関連)+0.0199 [+0.0045, +0.0359]、2 値(grade >= 1 を関連)+0.0018 [-0.0056, +0.0086](0 を含む)。

**judge の識別力(この結果の限界を決める部分)**:
- grade ヒストグラム(2,246 ペア): 0 が 79(3.5%)、1 が 197(8.8%)、2 が 7(0.3%)、**3 が 1,963(87.4%)**、4 が 0。Coder は grade 4 を一度も付けません。
- 150 query のうち judge 済み pool に grade の変動があるのは 60 で、残り 90 は定数(89 が全部 grade 3)で差に 0 しか寄与しません。
- 全ペアに grade 3 を付ける定数 baseline の NDCG@10 は base 0.9976、overlay 0.9991(差 +0.0014 [-0.0009, +0.0048])。ランダムな 10 件の期待値は 0.9207 で、base(0.9096)はそれを下回ります。
- 差を生んでいるのは grade 0 か 1 の項目数(top 10 当たり base 1.347、overlay 1.180、差 -0.167 [-0.287, -0.053]。絶対数は 202 対 177)で、ロボットや task が粗く合わないものを数えているに過ぎず、視覚的な一致は見られません。
- ER `er-v` との共有ペアは 154(和集合の 6.85%)で、QWK 0.0699 [-0.049, +0.193]、exact 0.110 [0.059, 0.165]。定数 grade 3 の exact は 0.058、ER を見て選ぶ最頻定数(grade 1、上限を与える)は 0.383。Coder は最良の定数に勝てません。154 件のうち 148 件が base の top 10 にあり、overlay のみのペアについてはほとんど検証できません。
- 位置が変わっても grade の多重集合は 113 query で同一で、NDCG が異なるのは 51 query(絶対差の平均 0.043)です。位置変化の大半はこの judge には見えません。
- 決定性: fresh cache で 100 ペアを再実行し 100/100 が同一(orchestrator が実行、このディレクトリからは再現できない)。judge 失敗は 3 ペア(決定的失敗)。

**判定: INCONCLUSIVE**。報告書の結論は、区間は全体で 0 を除外する(3 種の cluster 単位と 3 種の gain で成立)が、judge の識別条件を満たさない(最良の定数に勝てず、87% が 1 つの値で、90/150 の pool に変動が無い)ため、A-68 項目 6 により「証拠なし」とする、というものです。「variation が小さすぎる」の閾値は評価者の運用上の選択であり、別の閾値は判定の文言を変えるが数値は変えない、と同報告書は注記しています。serving の推奨はしていません。言えるのは、この Coder の採点では overlay の top 10 に grade 0 か 1 のペアが少ない(177 対 202、主に英語)という狭い事実だけです。

#### 3.4 agent 実験

##### 3.4.1 E5a pilot(6 ペア、2026-12-21)

出典: `docs/benchmarks.md`(Agent pilot)、`docs/plans/log-phase-7-4.md`、`docs/plans/decisions-2.md` D-088。

partition `gemini-robotics-er-2-preview__er-agent-v1__a92893e2`、prompt set `er-agent-v1`(sha256 `03ce572f6737b4d965e60729d6f9f1f101d3acee66ce0a315469df037745513c`)。6 ペア、51 model turn、失敗 0、invalid-call 率 0.0%(上限 30%)、実費 $0.7443(見積 $1.5346)、ペア当たり $0.124(見積 $0.2558、上限 $0.3837)。成功率は no-peeking 規則により読んでおらず、**pilot から効果についての情報は得られていません**。prompt の `t=` プレースホルダと tool 結果の 600 token 上限という nit は、ユーザーのレビュー済み文言を変えると pilot が無効になるため未変更です(D-088)。

##### 3.4.2 E5b: 100 ペアの agent 実験 — **実行していません**

D-093(2026-12-22)でユーザーは E5b を承認しました(期待 $25.58、上限約 $32)。しかし 2026-12-23 に「E5c だけ実行。E5b は一旦見送り」と答え(D-101)、E5b は**延期**されました。取り消しではなく、D-093 の承認は記録に残りますが再度の go が必要です。**したがって S / N / T の成功率も Delta も、この報告書には 1 つもありません**。「tool 付き agent が効くか」という E1 の問いは未回答です。

##### 3.4.3 E5c: ER plan stage(2026-12-23 実行)

出典: `data/reports/p7/e5c/run.log`(末尾の要約行を確認)、`docs/plans/decisions-3.md` D-101。

dry run の見積は期待 $4.3200(上限 `--max-usd` $5.40、caps 基準の理論上限は $17.5040)で、`--confirm-estimate 4.3200` で実行しました。partition `gemini-robotics-er-2-preview__er-plan-v1__8f0f447c`。

| 項目 | 値(run.log) |
| :--- | :--- |
| 訪問した slot | 400 / 400(停止理由は exhausted、目標 300 採用) |
| model call | 800(ok 800、失敗 0) |
| 採用 / 却下 | 286 / 114 |
| 却下理由 | outside_workspace 99、ik_unreachable 14、path_blocked 1 |
| 実費 | $4.2565(ledger) |

scenario 別(run.log):

| scenario | 採用 | 却下 |
| :--- | ---: | ---: |
| bin_place | 92 | 8 |
| shelf_place | 93 | 7 |
| stack | 74 | 26 |
| cluttered_pick | 27 | 73 |

目標 300 に対し採用 286 で、全 slot を訪問したので corpus は 286 episode になります(300 ではない)。この数字は D-101 の記録とも一致します。

**解釈(出典に無い推論を含む)**: 却下の 99/114(約 87%、除算は本書)が outside_workspace で、却下の 73/114 が cluttered_pick(同)に集中しています。ただし run.log は却下理由を scenario 別には出していないため、cluttered_pick の却下がどの理由に偏るかは `(不明: 出典に記載なし)`、計画が却下された原因(ER の位置指定の誤りか、workspace box が保守的すぎるのか)も出典からは分かりません。plan の採用は物理的な実行可能性の check を通ったという意味だけで、**実行して成功するかは未測定**です(`bench-erplan` の Pass 1 と Pass 2 は未実行、`bench-erplan-ref` との対比も `P7-E6` 待ち)。所要時間(Pass 0 のレンダリングを含む)は `(不明: 出典に記載なし)`。

### 4. コストと承認の台帳

出典: `docs/benchmarks.md`(Paid runs and spend)、`docs/plans/decisions-2.md` D-078 から D-093、`docs/plans/decisions-3.md` D-101、`docs/plans/log-phase-7-4.md`、`configs/api_prices.yaml`(価格のみ)、`configs/providers.yaml`(上限のみ)。

**価格**(ユーザーが記入): `gemini_api/gemini-robotics-er-2-preview` は入力 $2.00/Mtok、出力 $10.00/Mtok、batch_factor 0.5(ファイルのコメントは、2026-12-31 までは $1.00 と $5.00 で、高い方が安全側とする)。

**実行済みの paid run**(括弧内の第1部対象の行も合計のため載せています):

| run | 承認 | 見積(USD) | 実費(USD) | 実費 / 見積(本書の除算) |
| :--- | :--- | ---: | ---: | ---: |
| P7-A5 pilot(第1部) | D-082 | 0.9661 | 1.6439 | 1.70 |
| P7-A6 base run(第1部) | D-083 | 42.4763 | 38.8232 | 0.914 |
| P7-C2 audit(第1部) | D-087 | 9.9755 | 9.1542 | 0.918 |
| B3 overlap、er-v、500 ペア | D-087 | 9.6562 | 7.7715 | 0.805 |
| B3 overlap、er-vf、500 ペア | D-088 | 9.9739 | 7.8060 | 0.783 |
| B3 visual-v1 pilot、er-v、450 ペア | D-088 | 8.9628 | 7.2222 | 0.806 |
| K2a caption pilot、60 segment | D-088 | 0.8626 | 0.8235 | 0.955 |
| E5a agent pilot、6 ペア | D-088 | 1.5346 | 0.7443 | 0.485 |
| K2b caption full、2,763 call | D-093 | 40.1838 | 38.6917(課金額。報告 usage は 38.3436) | 0.963(課金額基準) |
| D3 media parse、60 件 | D-093 | 0.4060 | 約 0.35 | 約 0.86 |
| E5c plan stage、800 call | D-093、D-101 | 4.3200 | 4.2565 | 0.985 |
| Coder text judge(K2) | D-097 | $0(local) | $0(API 無し、model 時間約 30 分) | 適用外 |

出典: 上 10 行は `docs/benchmarks.md` の paid runs 表と `decisions-2.md`、E5c は `decisions-3.md` D-101 と `run.log`、Coder は `log-phase-7-5.md`。

**ledger の合計**: usage 行の合計は、E5c 前が $112.68(er_bench 40.47、er_annotate 48.32、er_judge 22.80、er_agent 0.74、media_query 0.35)、E5c 後が $116.9368(D-101)。ledger は reserve と settle が等しく(E5c 前で 6,979 件ずつ)、usage 行は 6,976 件でした(`docs/benchmarks.md`)。guard が課金する額は「報告額とトークン見積の大きい方」で、K2b では報告額 $38.3436 に対し課金額が $38.6917(差 $0.3481)、課金ベースの合計は E5c 前で約 $113.03 です。E5c の $4.2565 が課金ベースか usage ベースかは出典から分からず、E5c 後の課金ベース合計は `(不明: 出典に記載なし)` です。ユーザーの累積上限は $150(D-093)で、残りは $150 から $116.9368 を引いた $33.06(D-101 も同じ値)。

**task ごとの上限と実費**(`configs/providers.yaml` の `budget_usd` と benchmarks の内訳、E5c 前):

| task | 上限(USD) | 実費(USD) | 備考 |
| :--- | ---: | ---: | :--- |
| er_bench | 45 | 40.47 | D-078 |
| er_judge | 75 | 22.80 | D-078。1,452 call、$22.799694(judge-part2) |
| er_annotate | 55 | 48.32 | 10 から 40(D-087)、40 から 55(D-093) |
| media_query | 5 | 0.35 | D-078 |
| er_agent | 40 | 0.74 + E5c | 30(D-081)、40(D-093)。E5c の task 別内訳は読んでいない |

**承認の経緯(Q-16: 1 ドル未満でも paid run は 1 回ごとに dry run とユーザー承認)**: D-078(2026-12-19、上限の承認)、D-080(条件付き wave の go)、D-081(`er_agent` 30、`er_annotate` 40 を上限として承認、行は run 承認まで未設定)、D-082(価格をユーザーが記入、key 制限を確認、pilot 承認)、D-083(base run、約 $42 を `--confirm-estimate 42.4763` で承認)、D-087(audit と overlap の er-v。visual-v1 全量 $88.68 は上限 $75 を超えるため承認せず)、D-088(4 本を 1 本ずつ)、D-093(2026-12-22: K2b、E5b、その後 E5c と corpus build、D3 を承認、上限を `er_annotate` 55、`er_agent` 40 に引き上げ、`ROBOSEARCH_API_BUDGET_USD` は run ごとに「ledger 累計 + その run の上限」とし累計 $150 を超えない)、D-097(Coder)、D-101(E5c のみ実行、E5b 見送り)。**承認されていない/実行していないもの**: visual-v1 の残り 4,050 ペア(pilot 単価で約 $65.00、上限の残り $52.20 に収まらない)、K2c(pool 補完、最大約 $7.4)、E5b、プロンプト修正の再実行、ER の ablation、batch 実行。

**API guard が実際に止めた/防いだ事象**(事実のみ):
- P7-A5 pilot: 71 call(ok 70、失敗 1)、$1.2522 を使った時点で `--max-usd 1.2076` により停止。残り 24 call(約 $0.4)の再開はユーザーが承認しました。停止が上限を僅かに超えて起きた点が記録に残ります。
- D3: 最初の run が 28 call で `--max-usd` の停止に当たりました。停止判定は call ごとの上限見積を数えるためで、`--max-usd 1.0` で再開しました。
- 見積が task 上限を超える run は上限を上げるまで走りません(K2b の期待 $41.05 は `er_annotate` 上限 40 を超え、D-093 で 55 に引き上げ)。visual-v1 全量は `er_judge` 上限 75 を超えるため承認されませんでした。
- 価格エントリが無い間は dry run が終了コード 3 で終わる(テストで確認、D-082 で価格記入)。`er_agent` の行が無い間は終了コード 5(E5a まで事実上の kill switch)。
- B3 の最初の judge run は、`bench-medium` の一部 episode に `scenario_config_sha256` が無く ConfigMismatchError で最初の request の前に失敗し、ledger の行は 0 でした(guard ではなく前段の検査で止まった例)。
- judge の 2 回の run で、ledger の usage 行が judgment より 1 行多い(501 対 500、451 対 450)。原因はファイルから分からず `(不明: 出典に記載なし)`。

### 5. 確立した知見(根拠付き)

1. **er-v は、physics の facts で決まる 500 ペアでは 7B と一致しない**(QWK -0.065 [-0.171, 0.049]、null の内側)。Source: `judge-overlap.md`。両 judge は見ている情報が違い(ER は pixel、7B は facts)、どちらも相手の参照にならない、というのが frame review の解釈です。
2. **facts を与えると ER の gate 整合は大きく上がるが、これは facts の読み取りの改善であり視覚能力の証拠ではない**(gate AUC 0.569 から 0.878、7B 対比 +0.227 [0.118, 0.334]、QWK は +0.263 [0.114, 0.409])。同時に、ER は 5 段階の上端に偏る(57.2% が grade 4)。Source: `judge-part2.md`。
3. **visual query に対する er-v の gate AUC は overlap と同水準(0.586 対 0.569)で、go 基準の前半を満たさない**。pool の構成だけで得られる AUC(0.708)を下回る。Source: `judge-part2.md` 第2節。
4. **どの judge も label source にはできない**(trust policy に judge の capability 行が無い、er-vf の grade を physics に近い特徴を使う ranker の held-out label に使うと label leakage 経路になる、人間の参照が無い)。Source: `judge-part2.md` 第4節、A-50 から A-58。
5. **media parse は、回答した時の robot_model 以外は検索を改善しない**。現行の safe plan(plain SigLIP2)は測定した全代替案より劣らず、`all_soft` は有意に悪化(-0.1083 [-0.1784, -0.0367])。Source: `analysis.md`、A-60。
6. **hard_filter は、この標本サイズでは原理的に到達できない**(60/60 でも Wilson 下限 0.9398)。Source: A-62。
7. **caption の post-check は、ER の caption の約 5 件に 1 件(18.2%)を事実との矛盾で却下する**。最多は R8_wrong_object の 322 件、次が R2_success_claim の 163 件。caption 段階で ER が生む誤りの型の証拠として使えます。Source: `docs/benchmarks.md`、`k2/README.md`。
8. **caption overlay は検索結果を大きく動かす**(top 10 の 1,151/1,500 位置)。ただし動きの良し悪しは測れていません。Source: `k2/README.md`。
9. **ER plan の物理的な実現可能性検査の通過率は scenario で大きく違う**(bin_place 92%、shelf_place 93%、stack 74%、cluttered_pick 27%。いずれも 100 slot 中)。Source: `run.log`(率は本書の除算)。
10. **paid run の実費は、pilot を除いてすべて見積以下に収まった**(実費 / 見積は 0.485 から 0.985、上の表、本書の除算)。pilot だけが 1.70 倍の超過(1 枚の 320x240 frame が 258 ではなく 1,075 token だった)で、これを測定値で更新して以後の見積を置き直しました。Source: D-082、`docs/benchmarks.md`。

### 6. 確立していないこと、妥当性への脅威

| 項目 | 状態と根拠 |
| :--- | :--- |
| 視覚的 caption の質 | **未測定**。K2 の judge は ER caption を見ず frame も見ない(A-67 項目 4)。caption を frame と照合する vision judge は走っていない。K2 報告書「What is not known」 |
| K2 の judge の妥当性 | Coder は grade 3 が 87.4%、grade 4 無し、ER との QWK 0.07 [-0.05, 0.19]、最良定数に及ばない(0.110 対 0.383)。EN だけ動き JA は動かない理由も不明。人間との一致は不明 |
| K2 の pooling bias | pool は検証対象の 2 index の top 10 の和集合で、ER の er-v grade は和集合の 6.85% にしか無い。4,500 の er-v pool ペアのうち 4,050 は ER 未採点で、450 の採点済みのうち 296 は和集合の外 |
| K2 の circularity | caption は ER が書き、post-check は同じ facts で検査し、judge は facts と template caption を読む。facts を読む judge は caption の視覚内容を評価できない。英語 query で動く理由は他の原因と区別できない |
| overlay の効果は index 内部の変化かもしれない | 209/751 の共通 segment で RRF score が変わっている(再 embedding と BM25F 統計の変化)。この変化は retrieval の質とは別の意味を持ちうる(解釈) |
| agent 実験(E1) | **未実行**。E5a は mechanics のみ、E5b は見送り。tool の効果、S 対 N 対 T、Delta は一切不明 |
| ER plan の実行結果 | `bench-erplan` の Pass 1/2 は未実行。採用 286 件の plan が成功するか、`bench-erplan-ref` との差、replay(`qpos` 1e-6)は未測定 |
| ER judge の再現性 | 1 ペア 1 call で再実行は無い(`attempts` 1)。報告した区間は query や episode のサンプリング区間だけで、ER 自身のノイズの分は区間に含まれ、大きさは不明 |
| judge の人間参照 | 無い。frame review は language model 1 名の seed 付き/極端なサンプルで、評価者間一致は無い。visual-v1 の query も language model が書いた(ADR-0011 と同じ開示) |
| 7B の visual-v1 | 実行していない(heavy lock、約 45 分と見積)。go 基準の後半と ER 対 7B の visual 比較は未決 |
| video-leg 診断(RRF の video あり/なし NDCG@10) | 未実施。pool の RRF 行 3,000 のうち採点済みは 300(`judge-part2.md`)。pool は 2 つの ranker の top から作られた偏りを持つ |
| visual-v1 の gate | episode レベルの proxy で、関係(転倒、滑走など)は検査不能。AUC は ER が正しくても低く出うる |
| media の汎化 | 60 件、層は 8 から 12 件(robot と outcome だけ 30 件)、1 frame、1 prompt、繰り返し無し。クエリは index 済み corpus のレンダリングなので `current` は実画像に対して楽観的、MP4 経路は未測定、robot の誤りは腕が画面外の frame。Franka の rangefinder ray(B-91)との関係は `obstacle` の偽陽性にだけ示唆的(p 0.079) |
| media の分母の未決事項 | `media_parse.*` の cell が n = 60(棄権は誤り扱い)か回答数かは契約が決めていない。robot_model が `audit_only` と soft_boost の境界上で入れ替わる(A-63) |
| ledger の細部 | 一部の judge run で usage 行が 1 行多い原因は不明。E5c の task 別内訳と課金ベースの総額は未確認 |
| 評価者・orchestrator が書いた報告 | K2 報告書と media の analysis は evaluator の報告を orchestrator が保存(subagent は報告ファイルを書けない)。第三者の独立確認は caption と agent の結果には無い |

### 7. 未了作業と G7 の状態

**board**(`PLAN.md` のダッシュボード、2026-12-23): Phase 7 は 72 行中 DONE 66、DOING 1、TODO 5。DOING は `P7-E5`(E5a と E5c は実行、E5b は見送り、`bench-erplan` の corpus は未構築)。TODO は `P7-E6`(E 系の解析)、`P7-EV`(G7 の受入スクリプト `data/reports/p7/g7_accept.py`)、`P7-DOC`、`P7-RPT`(`docs/er-sim-bench-report.md`)と G7 の 5 行です。

**次の工程(承認が要るものは承認後)**: `bench-erplan` の Pass 1 と Pass 2(heavy lock、30 分を超える見込みならユーザーの所要時間承認が必要)、annotate、index、`P7-E6`(D-101 によれば plan の実現可能性のみを扱う)。E5b は再度のユーザーの go と fresh な dry run が必要です。`P7-EV`、`P7-DOC`、`P7-RPT`、G7 は E5b を「承認済みだが未実行」と明記しなければなりません(D-101)。E5 行を E5b 未実行のままどう閉じるか(DROPPED か延期か)は出典に書かれておらず `(不明: 出典に記載なし)` です。

**ユーザー判断待ち**(`docs/plans/handoff.md`): ADR-0023 の addendum A-59 から A-69(media の trust と K2 の Coder judge)の受理、audit の B-85(shelf/stack の drop の再ラベル)、B-86 から B-88、B-91(rangefinder ray)、基準 digest の再生成(古い `report.json` の削除に `data/` 配下削除の承認が必要)。

**G7 の状態**: **宣言されていません**。G7 行は P7-DOC と P7-RPT に依存し、受入は「全行が DONE か DROPPED」です。`docs/spec/phase7-embodied-reasoning.md` の G7-1 から G7-10 のうち、G7-3(API 無しで report を同じ digest で再生成)、G7-4、G7-5、G7-6、G7-7、G7-9(ledger と usage 行の一致、全 paid run に dry run と承認)は `P7-EV` のスクリプトで検証されるべき項目で、スクリプトは未作成です。この部の範囲で言えるのは、ledger の usage 合計が $116.9368 で上限内にあること、各 paid run に承認の記録があること、judge と media の報告が存在することだけで、検査としては未実行です。spec 本文(`docs/spec/phase7-embodied-reasoning.md`)は「paid run は未実行」という計画時点の記述のままで、`P7-DOC` で実装状態に書き直される予定です(本書の時点では古い)。

### 8. Phase 7 の横断的な教訓

**プロセス**
- *契約を先に、fixture を後に*: `schemas/er.py` の契約と ER mock を先に固め、コードはすべて paid call 無しで書いて 3 回レビューしました(RV1、RV2、RV3)。最初の paid run の前まで ledger は未使用のままでした(2026-12-19 のログ「ledger untouched」)。
- *レビューの規模感*(`log-phase-7-2.md`、`log-phase-7-3.md`): RV1 は major 1、minor 7、nit 3(blocker 無し)、修正を 2 周して harness の周回上限に達して閉じ、残余リスクを R-26 から R-28 に記録。RV2 は A 側 major 1、minor 4、nit 5、B 側 minor 6、nit 5。RV3 は A 側 major 3、minor 5、nit 4、B 側 major 2、minor 10、nit 5。いずれも paid run の前に見つけています。
- *事前登録と no-peeking*: E1 の統計と停止規則(12 ペア後の invalid-call 率 > 30% か費用が見積の 1.5 倍超なら停止、効果での停止は無い)は run の前に固定され、pilot の成功率は読まないという規則が守られました。K2 の妥当性チェック(A-68 項目 5)も結果の前に設計され、これが近定数 judge を「証拠なし」に格下げさせました。

**コスト管理**
- 見積を測定値で更新する習慣: pilot の 1.70 倍超過(frame 1 枚 1,075 token)を受け、`configs/pipeline/er/tokens.yaml` を測定値で置き換え、以後の見積は実費に近づきました。ただし K2b の見積が A-25 の約 $23 から約 $41 へ、E5b の見積が約 $17.5 から $25.58 へ上がったのも同じ再見積です。
- 1 回ごとの dry run、`--confirm-estimate`、`ROBOSEARCH_API_BUDGET_USD` を「累計 + その run の上限」に設定、task ごとの上限。サブエージェントは API を使わず、orchestrator だけが実行しました。
- 評価者の最初の推奨(visual-v1 全量を払わない、先に約 $7 の pilot)に沿ってユーザーが pilot だけを承認し(D-088)、全量の見積(第1部は約 $70 から $88.68 と記載)の支出を避けました。結果として pilot は go 基準を満たさず、残りは実行されていません。第1部が出した「上限の残り $67.23」は、その後の 2 run で $52.20 に更新されました(判定の時点の違い)。

**何がうまくいかず、どう見つかったか**
- judge の最初の paid run が、一部 episode の設定 hash の欠落で最初の request の前に失敗(ledger 行 0、費用ゼロ)。judge 専用の経路だけを緩める修正を debugger が行い、bench と audit は fail closed のままにしました。
- 12-22: audit の記録が bench と同じ partition に入るため、bench の report を再生成すると audit の episode が混ざり、固定した digest `b150bc29` が再現しないことを発見。bench report が sample と counterfactual host だけを採点するよう修正しました(audit の digest は不変)。
- 固定の 7B judge の重みが cache に無いという前提の崩れ(D-094、D-097): 再取得はユーザー承認が必要なため、ユーザーが Coder を選び、`judge` 行は変更せず別の label partition に出力し、結果には Coder cross-check と明記する運用にしました。
- ADR の記述と実装の乖離(A-23 の overlay の形、plan の slot 順序で cluttered_pick が飢える問題など)は、RV3 と addendum で ADR 側を実装に合わせて直しました。
- 一部の unit テスト(`test_pass2_shards_signals` の 3 件)が 2026-12-21 の終了時点で原因不明のまま失敗(B-90)。後日の最終ゲートの状態は `(不明: 出典に記載なし)` です。
- K2b の paid run 中に sim_smoke のテスト `test_repo_data_dir_untouched` が 1 回目に失敗し、2 回目に通りました(`log-phase-7-4.md`)。run 中にデータディレクトリが変わることとテストが衝突する典型例です。

**single-writer 規則**
- `pyproject.toml`、`configs/providers.yaml`、`configs/api_prices.yaml`(価格はユーザーのみが記入)、ADR 本文(architect のみ)、`docs/plans/**` と `docs/spec/**`(orchestrator)は直列化された手順で更新しました。subagent は `data/reports/` 以外に報告ファイルを書けないため、K2 と media の解析は評価者の報告を orchestrator が保存しました。`data/` 配下の削除は毎回ユーザー承認(古い pilot report の削除は D-084 で承認、`__pycache__` は未削除で残る)。
- RV2 の修正 wave で dev-sim の agent が 1 回、スコープ外の `ruff --fix` と format をリポジトリ全体に誤って走らせました(import の並び替えのみ、3 件、2 ファイル)。ログは、最終の全ツリー format とゲートの実行がこれを覆うと記録しています(`log-phase-7-2.md`)。共有ツリーで複数の writer が動く運用の弱点です。

**評価の姿勢**
- すべての judge 報告が、評価者自身が language model であること、frame review が 1 名の標本であることを開示しています。結果に「INCONCLUSIVE」「測定不能」と書ける仕組みを事前に用意したことが、近定数の judge の数字を成果として報告する誤りを防ぎました。

### Source index

- `data/reports/p7/judge/judge-overlap.md`(第1節から第7節)
- `data/reports/p7/judge/judge-part2.md`(第1節から第6節)
- `data/reports/p7/queries/visual-v1/README.md`
- `data/reports/p7/media/analysis.md`
- `data/reports/p7/media/gemini-robotics-er-2-preview__media-parse-v1__7c4f67cb/report.md`
- `data/reports/p7/k2/README.md`、`data/reports/p7/k2/analysis/report.md`、`data/reports/p7/k2/analysis/tables.md`
- `data/reports/p7/e5c/run.log`(dry run 冒頭と末尾の要約行のみ。ログの大半はレンダリング警告)
- `docs/decisions/0023-embodied-reasoning-er2.md`(D-8、D-9、A-21 から A-25、A-59 から A-69)
- `docs/plans/decisions-2.md`(D-071 から D-095)、`docs/plans/decisions-3.md`(D-097、D-101)
- `docs/plans/log-phase-7-2.md`、`log-phase-7-3.md`、`log-phase-7-4.md`、`log-phase-7-5.md`
- `docs/plans/tasks-phase-7.md`、`docs/plans/tasks-phase-7b.md`、`PLAN.md`(ダッシュボード)、`docs/plans/handoff.md`
- `docs/benchmarks.md`(Phase 7 の各節)、`docs/spec/phase7-embodied-reasoning.md`
- `configs/api_prices.yaml`(価格のみ)、`configs/providers.yaml`(`budget_usd` のみ)
