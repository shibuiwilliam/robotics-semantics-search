# Code as Search Policies：検索プログラムを動的に生成するAgentic Searchの設計

調査基準日：2026年12月22日

> 本稿は、ロボティクスにおけるCode as PoliciesをAgentic Searchに応用するための調査・設計提案である。Code as Search Policies（CaSP）は本稿における提案名称であり、既存の標準規格や確立された学術用語ではない。掲載コードは仮想SDKを想定した設計例であり、動作確認済みの製品実装ではない。

## 1. エグゼクティブサマリー

ロボティクスAIにおける **Code as Policies（CaP）をAgentic Searchに応用することは、非常に有望なアプローチ**です。

一般的なAgentic Searchでは、LLMが検索クエリを生成し、検索APIを呼び出し、検索結果を解釈して、次の検索クエリを生成します。これに対し、Code as Policiesの思想を取り入れたAgentic Searchでは、LLMは検索クエリだけでなく、検索の目的を達成するための検索アルゴリズムや検索プログラムそのものを動的に生成します。

つまり、AIに検索システムを使わせるだけではなく、**AIが目的に応じて検索システムの使い方をプログラミングする**というパラダイムです。

2026年には、この方向性に非常に近い研究および商用実装が登場しています。

- **Search as Code（SaC）**：Perplexityが2026年6月に発表した、検索プリミティブを組み合わせるプログラムをAIが生成する検索アーキテクチャ。[技術報告](https://research.perplexity.ai/articles/rethinking-search-as-code-generation)
- **Programmatic Search Agent（PSA）**：2026年10月に公開された、検索候補の保持、加工、再ランキング、証拠抽出までをプログラミングする研究。[論文](https://arxiv.org/abs/2610.06689)
- **Programmatic Tool Calling**：OpenAIやAnthropicが提供する、AIが生成したコードから複数のツールをプログラマティックに呼び出す仕組み。[OpenAI](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling) / [Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling)

本レポートでは、これらを踏まえ、さらにロボティクスにおけるCode as Policiesのリアクティブな制御、階層的コード生成、ポリシーの再利用という思想を取り入れた、**Code as Search Policies（CaSP）** という設計コンセプトを提案します。

```mermaid
flowchart TD
    subgraph S1[Traditional Search：人間がクエリを作る]
        A1[人間] --> B1[Query] --> C1[Search API]
    end
    subgraph S2[RAG：AIシステムが検索を利用する]
        A2[LLM] --> B2[Query] --> C2[Retriever]
    end
    subgraph S3[Agentic Search：AIが検索行動を逐次決定する]
        A3[LLM] --> B3[Tool Call] --> C3[Search API]
        C3 --> A3
    end
    subgraph S4[Code as Search Policies：AIが検索の制御プログラムを作る]
        A4[LLM] --> B4[Program] --> C4[Search Runtime]
        C4 -.-> A4
    end
```

このアプローチの本質は、検索エンジンの高度化だけではありません。検索エンジンを構成する機能をプリミティブとして公開し、**クエリごとに検索アプリケーションを動的に構築する検索基盤**へと発展させることにあります。

## 2. Code as Policiesとは何か

### 2.1 ロボティクスにおけるCode as Policies

Code as Policiesは、Google Researchの研究者らが2022年に公開し、ICRA 2023で発表した手法です。

原論文：[Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753)

従来のロボティクスでは、エンジニアが事前にロボットの行動プログラムを実装するか、機械学習によって制御ポリシーを学習します。

Code as Policiesでは、LLMに自然言語の指示とロボットの操作APIを与え、ロボットの行動を制御するプログラムを生成させます。生成されたプログラムは、センサーから得られる情報を処理し、制御APIを呼び出し、必要に応じて条件分岐や繰り返し処理を実行します。

例えば、次のような自然言語の指示を考えます。

> 赤いブロックを探して、空いている青い箱の中に入れてください。

LLMは、概念的には以下のようなコードを生成します。

```python
objects = detect_objects()

red_blocks = [
    obj for obj in objects
    if obj.color == "red"
    and obj.type == "block"
]

blue_boxes = [
    obj for obj in objects
    if obj.color == "blue"
    and obj.type == "box"
    and obj.is_empty
]

if red_blocks and blue_boxes:
    block = red_blocks[0]
    box = blue_boxes[0]

    pick(block.position)
    place(box.position)
```

この例では、AIは単に操作APIの呼び出し順序を決定しているわけではありません。観測結果の加工、条件分岐、対象の選択、制御のロジックまで生成しています。

### 2.2 Code as Policiesの重要な特徴

| 特徴 | 内容 |
|---|---|
| API Composition | 既存の操作APIを組み合わせる |
| Program Synthesis | 自然言語から実行可能なプログラムを生成する |
| Reactive Policy | 観測結果に応じて動作を変更する |
| Hierarchical Code Generation | 複雑な処理を関数に分解して階層的に生成する |
| Generalization | 未知の指示や環境に対応する |
| Deterministic Execution | 通常のプログラムとして決定論的な制御を記述できる |

ここで重要なのは、LLMがロボットのすべての低レベル制御を実装する必要はないことです。ロボット側には、物体検出、位置取得、移動、把持などの安定したプリミティブが存在します。LLMはそれらを組み合わせる上位のプログラムを生成します。

この責務分離は、検索システムにもそのまま適用できます。

### 2.3 ロボティクスと検索システムの対応関係

| ロボティクス | Agentic Search |
|---|---|
| 物理世界 | 情報空間・知識空間 |
| センサー | 検索API・データ取得API |
| 物体認識 | エンティティ抽出・文書分類 |
| 物体の位置 | 文書ID・チャンクID・グラフ上のノード |
| ロボットの内部状態 | 検索の中間状態 |
| 移動・把持API | Retrieve・Filter・Traverse・Extract |
| 行動計画 | 検索計画 |
| フィードバック制御 | 検索結果に応じた追加検索 |
| タスク達成判定 | 検索目的・証拠充足度の判定 |
| 安全制約 | アクセス権限・予算・検索範囲 |
| Robot Policy | Search Policy |

ロボットが物理世界を探索して目的を達成するように、検索エージェントは情報空間を探索して目的を達成します。

したがって、Code as Policiesは単なるロボティクス固有の技術ではなく、**外部環境を観測し、プリミティブを組み合わせて目的を達成するエージェント全般の設計パターン**として解釈できます。

## 3. 関連研究・技術動向

### 3.1 関連研究の系譜

| 年 | 研究・技術 | 本提案との関連性 |
|---|---|---|
| 2020 | PyTerrier | 検索パイプラインの構成要素化・宣言的記述 |
| 2022 | Code as Policies | プリミティブを組み合わせた制御プログラム生成 |
| 2022 | ReAct | 推論・行動・観測の反復 |
| 2022 | IRCoT | 推論と検索の交互実行 |
| 2023 | Voyager | 生成したプログラムのスキル化と再利用 |
| 2023 | DSPy | LLMプログラムの構成と最適化 |
| 2023 | LLMCompiler | ツール呼び出しの依存関係解決・並列実行 |
| 2024 | CodeAct | 実行可能なコードによるエージェントの行動表現 |
| 2025 | Programmatic Tool Calling | コードからの複数ツールの呼び出し |
| 2026 | Dynamic Filtering | 検索結果の動的なプログラマティック処理 |
| 2026 | Search as Code | 検索パイプラインそのもののコード生成 |
| 2026 | Programmatic Search Agent | 検索候補の保持・加工・観測のプログラミング |

### 3.2 ReAct（2022年）

[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)

ReActは、推論、行動、観測を反復することで、エージェントが外部環境と相互作用しながらタスクを達成する手法です。検索エージェントの基本的なアーキテクチャとして広く応用されています。

ただし、検索APIを逐次呼び出す実装では、検索、結果の確認、フィルタリング、追加検索などの各段階でLLMによる意思決定が発生します。

Code as Search Policiesでは、この意思決定の粒度を変更します。個別のAPI呼び出しではなく、複数のAPI呼び出しやデータ処理を含むプログラムを一つの行動とみなします。

### 3.3 CodeAct（2024年）

[Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030)

ICML 2024で発表されたCodeActは、エージェントの行動を実行可能なPythonコードとして表現する手法です。

従来のFunction Callingでは、以下のようなJSONを生成します。

```json
{
  "name": "search",
  "arguments": {
    "query": "robotics foundation models",
    "top_k": 10
  }
}
```

CodeActでは、行動を以下のようなコードとして表現できます。

```python
queries = [
    "robotics foundation models",
    "vision language action models",
    "robot learning foundation models",
]

results = []

for query in queries:
    results.extend(search(query, top_k=10))

results = deduplicate(results)
results = filter_by_year(results, min_year=2025)
```

コードを行動空間とすることで、複数の操作、変数の保持、条件分岐、反復、データ変換などを一体化できます。CodeActは汎用AIエージェントを対象としていますが、検索に特化させることでCode as Search Policiesの実行モデルとして利用できます。

### 3.4 LLMCompiler（2023年）

[An LLM Compiler for Parallel Function Calling](https://arxiv.org/abs/2312.04511)

LLMCompilerは、複数のツール呼び出しの依存関係を解析し、並列化するアーキテクチャです。例えば、5社の企業についてそれぞれ情報を検索して比較する場合、企業ごとの検索処理は独立しているため、並列化できます。一方、企業名を特定するための検索と、その企業の詳細情報を取得する検索には依存関係があります。

この考え方は、動的に生成された検索プログラムをDAG（Directed Acyclic Graph）や実行計画に変換する際に有用です。

### 3.5 Voyager（2023年）

[Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291)

Voyagerは、Minecraft環境において、LLMが生成した行動プログラムをスキルライブラリとして蓄積し、再利用するエージェントです。特徴は、環境からのフィードバックや実行エラーに基づき、プログラムを改善していくことです。

これを検索に応用すると、過去に成功した検索プログラムを検索スキルとして蓄積できます。例えば、以下のような検索スキルが考えられます。

- 学術論文の系譜を調査するスキル
- 複数企業の財務情報を比較するスキル
- 製品の仕様と価格を網羅的に取得するスキル
- 最新版と旧版のドキュメントを識別するスキル
- 障害ログから関連するデプロイを特定するスキル
- 相互に矛盾する情報の一次情報源を特定するスキル

この発想を取り入れると、検索システムが進化させる対象は、検索インデックスだけでなく検索戦略そのものになります。

### 3.6 Perplexity：Search as Code（2026年6月）

[Rethinking Search as Code Generation](https://research.perplexity.ai/articles/rethinking-search-as-code-generation)

今回の提案に最も直接的に関連する商用実装です。Perplexityは2026年6月1日、従来の検索サービスをプログラマブルな検索プリミティブに分解する、Search as Code（SaC）を発表しました。

| 構成要素 | 役割 |
|---|---|
| Reasoning Model | 検索戦略の立案とコード生成 |
| Compute Sandbox | 生成されたプログラムの実行 |
| Agentic Search SDK | 検索プリミティブの提供 |
| Search Infrastructure | 大規模な検索処理の実行 |

単純に既存の検索APIをPythonから呼び出すだけではなく、検索スタックの構成要素を細粒度なSDKとして公開することが重要な特徴です。

Perplexityによる2026年6月の公表値は以下のとおりです（原資料のスコアを100倍して表示）。

| ベンチマーク | Perplexity SaC | OpenAI Responses | Anthropic |
|---|---:|---:|---:|
| DeepSearchQA | 87.1 | 73.3 | 81.5 |
| BrowseComp | 80.5 | 72.0 | 59.8 |
| HLE | 61.2 | 61.4 | 56.6 |
| WideSearch | 65.1 | 52.2 | 59.0 |
| WANDR | 38.6 | 13.0 | 15.2 |

モデル・検索基盤・実行環境が異なるシステム間の比較であり、コード生成単独の効果ではありません。同一のPerplexity検索基盤を利用した従来方式との比較でも、DeepSearchQAで19.77ポイント、WANDRで12.00ポイントの改善が報告されています。ただし、これはベンダー自身による評価であり、第三者による独立した検証とは区別する必要があります。

### 3.7 Programmatic Search Agent（2026年10月）

[Programmatic Search Agents: Extending Agentic Search Beyond Query Reformulation](https://arxiv.org/abs/2610.06689)

2026年10月5日に公開された、今回のテーマに極めて近い研究です。この研究では、従来のAgentic Searchの課題として、適切な情報を含む文書が検索されていても、検索パイプラインのランキングや抽出処理によって必要な情報がLLMに届かないことを指摘しています。

| 仕組み | 内容 |
|---|---|
| Persistent Candidate Workspace | 検索候補をLLMのコンテキスト外に保持する |
| Flexible Primitive Composition | 検索・フィルタ・再ランキング・抽出などをコードで組み合わせる |
| Selective Evidence Presentation | LLMに何を観測させるかを動的に決定する |

特に興味深いのは、検索クエリの最適化だけでなく、**検索された情報の取り扱い自体をエージェントの制御対象にする**点です。

| ベンチマーク | タスク成功率の改善 | 最終ステップのトークン数 |
|---|---:|---:|
| InfoSeek-Eval | +4.00 pt | −28.3% |
| BrowseComp-Plus | +7.56 pt | −33.9% |

5種類のモデルを用いた評価における、クエリベースのエージェントとの比較です。モデルのタスク固有の追加学習なしで改善が報告されています。ただし、現時点ではプレプリントとしての研究結果です。

### 3.8 Anthropic・OpenAI：Programmatic Tool Calling

Programmatic Tool Callingは、LLMが生成したプログラムからツールを呼び出し、中間結果をプログラム内部で処理する仕組みです。

公式資料：

- [Anthropic Programmatic Tool Calling](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling)
- [Anthropic Improved Web Search with Dynamic Filtering](https://claude.com/resources/articles/improved-web-search-with-dynamic-filtering)
- [OpenAI Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)

Anthropicは2026年に、Web検索結果を動的に生成したコードで加工するDynamic Filteringも発表しています。BrowseCompとDeepSearchQAの評価では、平均11%の性能改善と24%の入力トークン削減を報告しています。ただし、コード生成に伴うコストもあるため、入力トークンの削減が必ずしも総コストの削減につながるわけではありません。

このような仕組みにより、Code as Search Policiesの実現には、必ずしも独自のエージェントランタイムをゼロから開発する必要はなくなっています。

## 4. 従来のAgentic Searchの課題

### 4.1 検索クエリと検索戦略が分離されていない

一般的な検索システムは、次のようなAPIを提供します。

```python
search(
    query: str,
    top_k: int = 10,
    filters: dict = None,
) -> list[Document]
```

しかし、その内部では多くの処理が行われています。

```mermaid
flowchart TD
    A[Search API] --> B
    subgraph P[固定された検索パイプライン]
        B[Query Preprocessing] --> C[Retrieval] --> D[Filtering]
        D --> E[Reranking] --> F[Chunk Selection] --> G[Result Formatting]
    end
    G --> H[Top-K Results]
```

LLMがクエリをどれほど工夫しても、検索エンジン内部のランキング、チャンク抽出、候補の保持、重複排除などの戦略が固定されていれば、検索能力には制約があります。

### 4.2 検索目的によって最適なアルゴリズムは異なる

| 検索目的 | 適した検索戦略 |
|---|---|
| 特定のエラーコードを探す | 完全一致・全文検索 |
| 類似する事例を探す | ベクトル検索 |
| 技術の歴史を調べる | 時系列検索・引用グラフ探索 |
| 複数製品を比較する | 並列検索・構造化抽出・JOIN |
| 原因と結果を調査する | マルチホップ検索 |
| 現在有効な業務規則を探す | バージョン・有効期間の絞り込み |
| 網羅的な市場調査 | クエリ展開・集合演算・網羅性評価 |
| 情報の真偽を確認する | 一次情報源の探索・反証検索 |
| 類似するが異なる文書を探す | 差分抽出・エンティティ解決 |

従来のRAGでは、一つの検索パイプラインを多様な検索目的に適用しようとします。しかし、検索タスクごとに検索処理を生成できるのであれば、すべてのユースケースを一つの汎用的な検索アルゴリズムに押し込める必要はありません。

### 4.3 LLMのコンテキストがデータ処理基盤になっている

従来のAgentic Searchでは、検索結果をLLMに渡して以下の処理をさせることがあります。

- 大量の検索結果から重複を排除する。
- 日付順に並び替える。
- 特定の条件を満たすデータを選択する。
- 数値を集計する。
- 複数のデータソースを突合する。

こうした処理は、意味理解を必要としない部分については、一般的なプログラムで実行する方が効率的かつ正確です。

LLMを、検索結果をすべて処理する計算機として使うのではなく、**検索プログラムを設計するコントロールプレーンとして使う**べきです。

## 5. 提案：Code as Search Policies

### 5.1 基本コンセプト

**自然言語で与えられた検索目的に対して、検索プリミティブを組み合わせた実行可能な検索ポリシーをAIが生成し、検索結果や環境の状態に応じてそのポリシーを実行・修正・再利用するアーキテクチャ。**

ここでいうSearch Policyは、単純な検索クエリではありません。検索対象、検索方法、探索範囲、結果の加工、終了条件、証拠の品質基準などを包括的に記述するプログラムです。

```mermaid
flowchart TD
    O[Search Objective] --> G[LLM / Policy Generator]
    G --> P[Search Policy: Python / DSL / Search IR]
    P --> R
    subgraph R[Search Runtime]
        direction LR
        R1[Retrieve] --> R2[Filter] --> R3[Rerank]
        R4[Traverse] --> R5[Extract] --> R6[Verify]
    end
    R --> V[(Vector DB)]
    R --> S[(Search Index)]
    R --> K[(Knowledge Graph)]
    R -. Feedback .-> G
```

### 5.2 検索における制御ポリシー

従来のAgentic Searchを、状態に応じて次の行動を決めるポリシーとして表現すると、以下のようになります。

$$
a_t=\pi_{\theta}(q,s_t)
$$

ここで、$q$ は検索目的、$s_t$ は現在の検索状態、$a_t$ は検索APIの呼び出しなどの行動です。

CaSPでは、LLMが直接行動を選択するのではなく、行動を制御するプログラムを生成します。

$$
p_t=G_{\theta}(q,s_t,\mathcal A,\mathcal C)
$$

$$
(s_{t+1},o_t)=\operatorname{Exec}(p_t,s_t)
$$

| 記号 | 意味 |
|---|---|
| $G_\theta$ | LLMによるプログラム生成 |
| $p_t$ | 生成された検索ポリシー |
| $\mathcal A$ | 利用可能な検索プリミティブ |
| $\mathcal C$ | 制約・権限・実行予算 |
| $s_t$ | 現在の検索状態 |
| $o_t$ | LLMへの観測結果 |

生成されたプログラムは、複数の検索操作を含むことができます。また、プログラムの中で観測結果に応じた条件分岐を記述できるため、必ずしも毎回LLMに制御を戻す必要はありません。

これは強化学習における時間的に抽象化された行動、いわゆるMacro-actionやOptionsの考え方とも親和性があります。

### 5.3 Search Objectiveの構造化

検索目的を単なる文字列として扱うのではなく、検索タスクの仕様として構造化します。

```python
class SearchObjective(BaseModel):
    question: str

    intent: Literal[
        "lookup",
        "comparison",
        "exploration",
        "verification",
        "aggregation",
        "multi_hop",
    ]

    required_entities: list[str]
    required_attributes: list[str]

    temporal_constraints: dict
    source_constraints: dict

    completeness_requirement: str
    evidence_requirement: str
    output_schema: dict
```

例えば、以下の検索を考えます。

> 2025年以降に発表されたVLAモデルを調査し、モデル構造、学習データ、対応ロボット、商用利用可能性を比較せよ。

この場合、検索目的は以下のような仕様に分解できます。

```json
{
  "intent": "comparison",
  "required_attributes": [
    "model_name",
    "architecture",
    "training_dataset",
    "robot_platform",
    "license"
  ],
  "temporal_constraints": {
    "published_after": "2025-01-01"
  },
  "source_constraints": {
    "preferred": [
      "original_paper",
      "official_repository",
      "official_documentation"
    ]
  },
  "completeness_requirement": "broad_coverage",
  "evidence_requirement": "attribute_level_citations"
}
```

このような検索仕様を先に生成することで、検索プログラムの妥当性を検証しやすくなります。

## 6. Search Primitive APIの設計

CaSPにおいて、最も重要な設計要素はSearch Primitive APIです。ロボティクスのCode as Policiesにおける移動、把持、観測などのAPIに相当します。

従来の`search()`という単一APIを提供するだけでなく、検索処理を構成可能なプリミティブに分解します。

### 6.1 検索プリミティブの分類

| 分類 | API例 | 役割 |
|---|---|---|
| Retrieval | `keyword_search()` | キーワード検索 |
| Retrieval | `vector_search()` | 意味的類似検索 |
| Retrieval | `hybrid_search()` | ハイブリッド検索 |
| Retrieval | `sql_query()` | 構造化データ検索 |
| Retrieval | `graph_search()` | グラフ検索 |
| Navigation | `fetch()` | 文書取得 |
| Navigation | `read_section()` | 文書の部分読み込み |
| Navigation | `grep()` | 文書内の文字列検索 |
| Navigation | `traverse()` | グラフの関係探索 |
| Navigation | `get_neighbors()` | 関連ノード取得 |
| Transformation | `filter()` | 条件による絞り込み |
| Transformation | `deduplicate()` | 重複排除 |
| Transformation | `join()` | 異なる結果の結合 |
| Transformation | `group_by()` | グループ化 |
| Transformation | `aggregate()` | 集計 |
| Ranking | `rerank()` | 再ランキング |
| Ranking | `fuse()` | 複数ランキングの統合 |
| Ranking | `diversify()` | 検索結果の多様化 |
| Semantic | `extract()` | 構造化情報抽出 |
| Semantic | `classify()` | 文書分類 |
| Semantic | `resolve_entity()` | エンティティ同定 |
| Semantic | `entailment()` | 証拠による主張の支持判定 |
| Verification | `verify()` | 証拠の検証 |
| Verification | `detect_conflicts()` | 情報の矛盾検出 |
| Verification | `check_freshness()` | 情報の鮮度確認 |
| Evaluation | `coverage()` | 検索目的の充足度 |
| Evaluation | `novelty()` | 新しい情報の獲得量 |
| Runtime | `parallel()` | 並列実行 |
| Runtime | `checkpoint()` | 実行状態の保存 |
| Runtime | `remaining_budget()` | 実行予算の取得 |

これらを組み合わせることで、検索タスクごとに異なる検索アルゴリズムを生成できます。

### 6.2 APIの抽象化レベル

検索APIは、単一の抽象化レベルだけでなく、複数の階層で提供することが望ましいです。

| レベル | レイヤー | 例 |
|---|---|---|
| L4 | Search Applications | `research_topic()`, `investigate_incident()` |
| L3 | Search Skills | `find_primary_source()`, `compare_entities()` |
| L2 | Search Operators | `retrieve()`, `rerank()`, `join()`, `extract()` |
| L1 | Storage & Index APIs | SQL, BM25, ANN, SPARQL, Cypher |
| L0 | Information Infrastructure | OpenSearch, Vector DB, RDB, Graph DB |

LLMは、簡単なタスクでは高レベルな検索スキルを利用し、複雑なタスクでは低レベルの検索オペレーターを組み合わせます。

高レベルなAPIだけでは表現力が不足し、低レベルなAPIだけではコード生成の難易度が高くなります。そのため、両方を提供することが重要です。

### 6.3 Search APIを自己記述的にする

LLMが検索プログラムを生成するには、APIのシグネチャだけでは不十分です。各プリミティブについて以下のメタデータを提供します。

```yaml
name: hybrid_search
description: Full-text and semantic hybrid retrieval

input:
  query: string
  top_k: integer
  filters: FilterExpression

output:
  type: CandidateSet

capabilities:
  supports_pagination: true
  supports_metadata_filter: true
  supports_snapshot: true

constraints:
  max_top_k: 200
  read_only: true

execution:
  parallelizable: true
  deterministic: false
  estimated_cost: medium

semantics:
  score_type: backend_specific
  exhaustive: false
```

このようなCapability Registryがあれば、LLMは各APIの特性を理解しながら検索プログラムを生成できます。また、ランタイムはAPIの入力制約やコストモデルを利用して、生成されたプログラムを検証・最適化できます。

特に`exhaustive: false`のような情報は重要です。Top-K検索しかできないAPIを繰り返し呼び出しても、すべての該当文書を取得できたことにはならないためです。

## 7. システムアーキテクチャ

### 7.1 全体アーキテクチャ

```mermaid
flowchart TD
    U[User / Agent] --> O
    subgraph C[Control Plane]
        O[Objective Analyzer] --> G[Search Policy Generator]
        G --> V[Policy Validator / Compiler]
        A[API Registry] -.-> G
        S[Skill Library] -.-> G
        R[Safety Rules] -.-> V
    end
    V --> E
    subgraph X[Execution Plane]
        E[Sandboxed Search Runtime]
        E --- B[Budget Manager]
        E --- W[Search Workspace]
        E --- F[Evidence Store]
        E --- M[Policy Monitor]
        E --- T[Trace Recorder]
        E --> SDK[Search Primitive SDK]
    end
    SDK --> D
    subgraph D[Data Plane]
        direction LR
        D1[(Search Engine)]
        D2[(Vector DB)]
        D3[(Graph DB)]
        D4[(RDB / APIs)]
    end
    F --> OUT[Evidence / Answer]
    M -. Feedback / Repair .-> G
```

検索ポリシーの生成・検証、実行環境、データ基盤の3つを分離します。

### 7.2 構成要素

| コンポーネント | 責務 |
|---|---|
| Objective Analyzer | 検索目的の構造化 |
| Policy Generator | 検索プログラムの生成 |
| Capability Registry | APIの機能・型・制約の管理 |
| Policy Validator | 生成コードの静的検証 |
| Policy Compiler | 実行計画への変換・最適化 |
| Search Runtime | プログラムの安全な実行 |
| Search Workspace | 中間状態・候補集合の保持 |
| Evidence Store | 出典付きの証拠の保持 |
| Budget Manager | コスト・時間・API回数の制御 |
| Policy Monitor | 進捗・失敗・異常の監視 |
| Policy Repair Agent | エラーや検索不足に応じた修正 |
| Skill Library | 検証済み検索ポリシーの再利用 |
| Trace Recorder | 実行履歴・観測可能性の確保 |
| Answer Synthesizer | 検索証拠に基づく回答生成 |

### 7.3 Search Workspace

このアーキテクチャでは、検索結果をすべてLLMのコンテキストに渡す必要はありません。検索候補をSearch Workspaceに保持し、LLMにはハンドルと必要な統計情報を返します。

```python
candidates = search.hybrid(
    query="robotics foundation models",
    top_k=200,
)
```

LLMには、200件の文書本文ではなく、以下のような情報を返します。

```json
{
  "handle": "candidate_set_001",
  "count": 200,
  "source_distribution": {
    "arxiv": 120,
    "github": 50,
    "official_blog": 30
  },
  "year_distribution": {
    "2024": 30,
    "2025": 80,
    "2026": 90
  }
}
```

その後、生成プログラムからこの候補集合を再利用します。

```python
papers = workspace.get("candidate_set_001")

recent_papers = papers.filter(
    published_year__gte=2025
)

selected = rerank(
    recent_papers,
    objective="vision language action models",
    top_k=20,
)
```

これにより、検索結果の再利用、条件の変更、別の観点からの再ランキングなどが可能になります。

**検索することと、検索結果をLLMに観測させることを分離する**のが重要です。

## 8. 具体的な検索プログラムの生成例

以下のコードは、CaSP用の仮想的なSDKを想定した設計例です。既存製品のAPIをそのまま利用した動作確認済みコードではありません。

### 8.1 ハイブリッド検索の動的構築

検索目的：

> Kubernetes上のLLM推論システムにおけるGPUメモリ不足の解決方法を調査せよ。

生成される検索ポリシー：

```python
async def search_policy(ctx, question):
    keyword_results, semantic_results = await ctx.parallel(
        ctx.keyword_search(
            query="Kubernetes CUDA out of memory OOM",
            top_k=50,
        ),
        ctx.vector_search(
            query=question,
            top_k=100,
        ),
    )

    candidates = ctx.rrf(
        [keyword_results, semantic_results]
    )

    candidates = ctx.deduplicate(candidates)

    candidates = ctx.rerank(
        candidates,
        query=question,
        top_k=30,
    )

    evidence = await ctx.extract(
        candidates,
        schema={
            "cause": "string",
            "symptom": "string",
            "solution": "string",
            "limitations": "string",
            "source": "citation",
        },
    )

    return evidence
```

従来であれば、ハイブリッド検索の方法、検索件数、再ランキングの件数などはシステムの実装時に決定していました。CaSPでは、それらを検索目的に応じて動的に決定できます。

### 8.2 リアクティブな検索ポリシー

検索目的：

> エンタープライズ向けAIエージェントの障害事例を網羅的に調査せよ。

この場合、必要な情報が十分に集まっているかどうかは、実際に検索するまで分かりません。

```python
async def search_policy(ctx, objective):
    evidence = ctx.new_evidence_set()

    topics = [
        "security",
        "reliability",
        "tool execution",
        "data leakage",
        "operational failures",
    ]

    for round_id in range(5):
        if ctx.remaining_budget().search_calls <= 0:
            break

        queries = [
            f"enterprise AI agent {topic} incident"
            for topic in topics
        ]

        results = await ctx.batch_search(
            queries,
            top_k=30,
        )

        new_evidence = await ctx.extract_incidents(
            results
        )

        evidence.merge(new_evidence)

        coverage = ctx.evaluate_coverage(
            evidence,
            objective,
        )

        if coverage.sufficient:
            break

        if ctx.novelty(evidence) < 0.05:
            break

        topics = coverage.missing_topics

    return ctx.build_result(
        evidence=evidence,
        unresolved=ctx.find_gaps(evidence, objective),
    )
```

この例はCode as Policiesのリアクティブポリシーに相当します。検索結果の充足度や新規情報の獲得量に応じて、プログラム自身が次の行動を決定します。

ただし、検索終了の判定に用いる`coverage`や`novelty`の品質が重要です。これらは真の網羅性を保証するものではなく、探索終了のための近似的な指標として利用します。

### 8.3 Wide Search：多数の対象を比較する

検索目的：

> 2025年以降に登場した主要なVLAモデルについて、アーキテクチャ、ライセンス、対応ロボットを比較せよ。

```mermaid
flowchart TD
    D[Discover Models] --> A[Model A]
    D --> B[Model B]
    D --> N[Model N]
    A --> PA[Paper / Repository / License]
    B --> PB[Paper / Repository / License]
    N --> PN[Paper / Repository / License]
    PA --> J[Join / Verify / Compare]
    PB --> J
    PN --> J
    J --> O[構造化された比較データ]
```

対象の発見、対象ごとの並列検索、属性単位の証拠抽出、結果の統合を行います。

```python
async def research_model(ctx, model_name):
    papers, repositories, docs = await ctx.parallel(
        ctx.search_papers(model_name),
        ctx.search_repositories(model_name),
        ctx.search_official_docs(model_name),
    )

    sources = ctx.merge(
        papers,
        repositories,
        docs,
    )

    return await ctx.extract(
        sources,
        schema=ModelSpecification,
    )


async def search_policy(ctx, objective):
    models = await ctx.discover_entities(
        query=objective.question,
        entity_type="VLA model",
        published_after="2025-01-01",
    )

    specs = await ctx.parallel_map(
        research_model,
        models,
        max_concurrency=10,
    )

    specs = ctx.resolve_entities(specs)

    specs = await ctx.verify_attributes(specs)

    return ctx.to_table(specs)
```

このようなタスクは、AIが1件ずつ検索する方法よりも、検索プログラムを生成する方法との相性が良いと考えられます。

### 8.4 GraphRAG・ナレッジグラフ探索

検索目的：

> ある技術がどの研究から派生し、どのプロダクトで利用されているかを調査せよ。

この場合、関連文書の意味的類似度だけではなく、技術間の関係を探索する必要があります。

```python
async def search_policy(ctx, technology):
    roots = await ctx.resolve_entity(
        name=technology,
        entity_type="Technology",
    )

    ancestors = await ctx.graph.traverse(
        roots=roots,
        relations=[
            "DERIVED_FROM",
            "CITES",
            "EXTENDS",
        ],
        max_depth=3,
    )

    applications = await ctx.graph.traverse(
        roots=roots,
        relations=[
            "IMPLEMENTED_BY",
            "USED_IN",
        ],
        max_depth=2,
    )

    graph = ctx.graph.merge(
        roots,
        ancestors,
        applications,
    )

    evidence = await ctx.verify_relations(graph)

    return evidence
```

グラフの探索方向、関係の種類、探索の深さを検索目的ごとに生成できます。RDF・OWL・SPARQL・SHACLなどを用いてオントロジーを整備しておけば、関係の意味や型の制約も検索プログラムの生成に活用できます。

### 8.5 時系列とバージョンを考慮した検索

企業内検索では、意味的に関連する文書よりも、その時点で有効な文書を取得することが重要な場合があります。

検索目的：

> 装置Aの現在有効なメンテナンス手順を取得せよ。

```python
async def search_policy(ctx, equipment_id, as_of):
    equipment = await ctx.get_equipment(
        equipment_id
    )

    manuals = await ctx.search(
        query="maintenance procedure",
        filters={
            "equipment_type": equipment.type,
            "document_type": "maintenance_manual",
            "approval_status": "approved",
        },
    )

    valid_manuals = ctx.filter(
        manuals,
        predicate=lambda doc: (
            doc.valid_from <= as_of
            and (
                doc.valid_to is None
                or as_of < doc.valid_to
            )
        ),
    )

    valid_manuals = ctx.remove_superseded_versions(
        valid_manuals,
        as_of=as_of,
    )

    if ctx.has_conflicting_versions(valid_manuals):
        return ctx.require_review(valid_manuals)

    return await ctx.extract_procedure(
        valid_manuals
    )
```

一般的なベクトル検索では、失効した古いマニュアルが検索上位に表示される可能性があります。しかし、Search Policyとして有効期間、承認状態、機種、版管理を明示的に扱えば、意味的関連性だけでは解決できない検索要件に対応できます。

## 9. 検索プログラムの実行方式

### 9.1 One-shot Policy Generation

最初に検索プログラム全体を生成し、最後まで実行する方法です。

```mermaid
flowchart TD
    A[Search Objective] --> B[Generate Complete Program]
    B --> C[Validate]
    C --> D[Execute Program]
    D --> E[Search Evidence]
    E --> F[Answer]
```

検索対象や処理内容を事前に決定できるタスクに適しています。メリットはLLM呼び出し回数が少ないことです。デメリットは予想外の検索結果に対応しにくいことです。

### 9.2 Incremental Policy Generation

検索プログラムを小さなセルや関数単位で段階的に生成する方法です。

```mermaid
flowchart TD
    A[Search Objective] --> B[Generate Program Cell]
    B --> C[Validate and Execute]
    C --> D[Update Workspace]
    D --> E{Evidence sufficient?}
    E -->|No| F[Observe Selected Evidence]
    F --> B
    E -->|Yes| G[Answer]
```

PSAの方式と近く、未知の情報空間を探索するタスクに適しています。検索結果に応じて、新しいプログラムを生成したり、既存の候補を別の方法で処理したりできます。

### 9.3 Hierarchical Policy Generation

Code as Policiesの階層的コード生成を検索に応用する方式です。LLMは最初に上位の検索プログラムを生成します。

```python
async def research_technology(topic):
    origins = await find_origins(topic)

    developments = await trace_developments(topic)

    implementations = await find_implementations(
        topic
    )

    conflicts = await verify_conflicting_claims(
        origins,
        developments,
        implementations,
    )

    return synthesize(
        origins,
        developments,
        implementations,
        conflicts,
    )
```

この時点で`find_origins()`などの関数が存在しなければ、LLMがその関数を追加生成します。

```mermaid
flowchart TD
    R[research_technology] --> O[find_origins]
    R --> H[trace_developments]
    R --> P[find_implementations]
    O --> O1[search_papers / sort_by_date / verify]
    H --> H1[graph_search / traverse / extract]
    P --> P1[search / resolve_entity / verify]
```

これは複雑な調査タスクにおいて有用です。また、生成された関数を個別にテストし、再利用することもできます。実際のシステムでは、再帰的な生成の深さ、生成できる関数数、APIの呼び出し回数を制限します。

### 9.4 Hybrid Policy Execution

実用上、最も有望なのは、One-shot、Incremental、Hierarchicalを組み合わせる方式です。

| 状況 | 実行方法 |
|---|---|
| 簡単な検索 | 通常の検索API |
| 定型的な複数検索 | One-shot Policy |
| 複雑だが構造化できる検索 | Hierarchical Policy |
| 未知の対象を探索する検索 | Incremental Policy |
| 既存スキルが存在する検索 | Skill Execution |
| 想定外の結果が得られた場合 | Replanning / Policy Repair |

すべての検索に対してコードを生成する必要はありません。検索目的の複雑さ、既存スキルの有無、検索に必要なコストに応じて実行方式を切り替えることが重要です。

## 10. Python・DSL・中間表現の選択

### 10.1 Pythonによる実装

LLMがPythonコードを生成する方式です。

メリットは、LLMが既にPythonを十分に学習していること、表現力が高いこと、既存のライブラリが利用できることです。一方、任意コード実行に伴うセキュリティリスクや、静的なコスト推定の難しさがあります。

### 10.2 Search DSL

検索処理専用のDSLを定義する方法です。

```text
SEARCH "robotics foundation models"
    USING HYBRID
    TOP 200

FILTER
    published_year >= 2025
    AND source_type IN ["paper", "official"]

DEDUPLICATE BY entity_id

RERANK
    BY "vision language action models"
    TOP 30

EXTRACT
    model_name,
    architecture,
    training_dataset,
    license

VERIFY
    USING PRIMARY_SOURCE

RETURN evidence
```

検索に特化しているため、安全性や検証可能性を高めやすくなります。

### 10.3 Search Intermediate Representation（Search IR）

さらに、生成したプログラムを型付きの中間表現に変換して実行する方式を提案します。

```json
{
  "nodes": [
    {
      "id": "retrieve",
      "op": "hybrid_search",
      "params": {
        "query": "robotics foundation models",
        "top_k": 200
      }
    },
    {
      "id": "filter",
      "op": "filter",
      "input": "retrieve",
      "params": {
        "published_year_gte": 2025
      }
    },
    {
      "id": "rerank",
      "op": "rerank",
      "input": "filter",
      "params": {
        "top_k": 30
      }
    },
    {
      "id": "extract",
      "op": "extract",
      "input": "rerank",
      "params": {
        "schema": "ModelSpecification"
      }
    }
  ],
  "output": "extract"
}
```

Search IRを利用することで、生成された検索プログラムを解析、検証、最適化できます。

例えば、メタデータによるフィルタリングを検索エンジン側で実行できる場合、検索後のフィルタリングではなく検索前の絞り込みとして実行できます。ただし、Top-Kの意味やランキング結果が変わることがあるため、最適化には演算の意味を理解した変換規則が必要です。

### 10.4 方式の比較

| 評価項目 | Python | Search DSL | Search IR |
|---|---|---|---|
| 表現力 | 非常に高い | DSLの設計次第 | IRの設計次第 |
| LLMの生成能力 | 高い | 学習例が必要 | スキーマで誘導可能 |
| 静的解析 | 難しい | 比較的容易 | 容易 |
| セキュリティ | 強い隔離が必要 | 制御しやすい | 制御しやすい |
| 実行最適化 | 難しい | 可能 | 非常に適している |
| デバッグ | 容易 | 実装次第 | 実行グラフで可視化可能 |
| 初期開発コスト | 低い | 高い | 中〜高 |
| 本番運用との相性 | 条件付き | 高い | 高い |

提案するのは、**PythonまたはPython風の制限付き言語をフロントエンドとし、Search IRに変換するコンパイラ方式**です。

ただし、任意のPythonコードを完全にIRへ変換することは困難です。そのため、検索SDKを利用する限定的な言語仕様を定めるか、IRに変換できない処理を隔離されたランタイムで実行するハイブリッド方式が現実的です。

## 11. Search Policy Compiler

CaSPを単なるコード生成エージェントから、本格的な検索基盤へ発展させるためには、Search Policy Compilerが重要になります。これは、データベースにおけるクエリオプティマイザの思想をAgentic Searchに応用するものです。

### 11.1 検索プログラムの最適化

以下のようなプログラムが生成されたとします。

```python
docs = retrieve(
    query="AI agent security",
    top_k=1000,
)

docs = filter(
    docs,
    source_type="paper",
)

docs = filter(
    docs,
    published_year__gte=2025,
)

docs = rerank(
    docs,
    top_k=20,
)
```

検索エンジンがメタデータによる事前フィルタリングをサポートしており、検索目的上も事前絞り込みが適切なら、コンパイラは次の実行計画を選択できます。

```python
docs = retrieve(
    query="AI agent security",
    top_k=1000,
    filters={
        "source_type": "paper",
        "published_year__gte": 2025,
    },
)

docs = rerank(
    docs,
    top_k=20,
)
```

これにより、不要なデータ転送や再ランキングを削減できる可能性があります。

### 11.2 検索コンパイラの最適化対象

| 最適化手法 | 内容 |
|---|---|
| Predicate Pushdown | フィルタリングを検索基盤側に移す |
| Projection Pushdown | 必要な属性のみ取得する |
| Parallelization | 独立した検索処理を並列化する |
| Common Subexpression Elimination | 重複した検索を統合する |
| Batch Execution | 複数のAPI呼び出しをまとめる |
| Lazy Evaluation | 必要になるまで検索を実行しない |
| Result Caching | 既に取得した検索結果を再利用する |
| Adaptive Top-K | 検索結果に応じて候補数を変更する |
| Cost-based Planning | コストモデルに基づいて実行計画を選ぶ |
| Dead Code Elimination | 最終結果に不要な処理を除去する |

検索処理には意味的な操作や非決定的なランキングが含まれるため、SQLのように常に等価変換できるわけではありません。そのため、各プリミティブについて、副作用、順序依存性、確率性、近似検索の性質、アクセス権限などをメタデータとして定義する必要があります。

## 12. 検索ポリシーの自律的な改善と再利用

### 12.1 Search Skill Library

Voyagerの思想を取り入れ、成功した検索ポリシーをスキルとして蓄積します。

例えば、ある検索プログラムが学術論文の調査で高い性能を発揮した場合、それを特定の検索クエリから切り離して汎用化します。

```python
@search_skill(
    name="research_academic_topic",
    version="1.0.0",
)
async def research_academic_topic(
    ctx,
    topic: str,
    from_year: int,
    required_attributes: list[str],
):
    ...
```

検索エージェントは、次回以降の検索でこのスキルを利用できます。スキル自体をベクトル検索やメタデータ検索の対象とすることで、過去の検索戦略を検索する仕組みも構築できます。

### 12.2 Search Policy Learning Loop

```mermaid
flowchart LR
    G[Generate] --> V[Validate] --> E[Execute]
    E --> Q[Evaluate] --> I[Improve] --> S[Store]
    S --> G
    S --> L[(Search Skill Library)]
    L --> G
```

この改善ループには、生成、実行、評価、修正、再評価、スキル登録の各プロセスが含まれます。

ただし、本番環境の検索エージェントが自由にスキルライブラリを書き換える設計は避けるべきです。生成されたスキルは、ユニットテスト、検索精度評価、セキュリティ検査、回帰テストを通過した後にバージョン管理して登録することが望ましいです。

### 12.3 Search Policy Factory

ここからさらに発展させると、検索ポリシーを継続的に開発・評価・改善するSoftware Factoryを構築できます。

| 階層 | 役割 |
|---|---|
| Search Runtime | 検索プログラムを実行する |
| Search Policy Generator | 検索プログラムを生成する |
| Search Policy Factory | 検索スキルを開発・評価・改善する |
| Search Platform Optimizer | API設計、検索基盤、コンパイラを改善する |

例えば、検索失敗ログを分析して、特定の検索スキルが不足していることを検出し、新しいスキルの候補を生成します。また、検索プリミティブの組み合わせを頻繁に生成している場合、その組み合わせを新しい高レベルAPIとして提供することもできます。

この仕組みにより、検索基盤そのものと検索戦略の双方を継続的に改善できます。

## 13. 検索品質の制御

### 13.1 検索の終了条件

通常のソフトウェア処理では、正しい結果が得られたかを比較的明確に判定できます。一方、検索では、まだ見つかっていない情報の存在を把握することが困難です。

そのため、検索終了の条件は複数の指標を組み合わせて設計します。

$$
\begin{aligned}
\mathrm{Stop}={}&\mathrm{BudgetExhausted}\\
&\lor\mathrm{EvidenceSufficient}\\
&\lor\mathrm{DiminishingReturns}
\end{aligned}
$$

例えば、以下の条件です。

- 必要な属性に対する証拠が揃った。
- 一次情報源による検証が完了した。
- 新たな検索によって得られる情報が少なくなった。
- 矛盾する情報について調査が完了した。
- 実行予算または時間の上限に達した。

予算切れによる終了と、十分な証拠が得られたことによる終了は区別しなければなりません。

### 13.2 Evidence-driven Search

検索結果を単にDocumentの集合として返すのではなく、主張と証拠の関係として管理します。

```python
class Evidence(BaseModel):
    evidence_id: str

    claim: str

    source_id: str
    source_uri: str
    source_version: str

    supporting_text: str
    source_offset: tuple[int, int]

    published_at: datetime | None
    retrieved_at: datetime

    supports_claim: bool
    verification_status: str

    retrieval_trace_id: str
```

さらに、検索結果には以下の情報を含めます。

```python
class SearchResult(BaseModel):
    evidence: list[Evidence]

    satisfied_requirements: list[str]
    unresolved_requirements: list[str]

    contradictions: list[dict]

    termination_reason: str

    policy_id: str
    execution_trace_id: str
```

これにより、検索エージェントは回答だけでなく、何を調べたか、どの情報が見つからなかったか、なぜ検索を終了したかを説明できます。

### 13.3 反証検索

検索エージェントには、最初に見つかった情報を支持する証拠ばかり集めるリスクがあります。そこで、検索プログラムの中に反証検索を組み込みます。

```python
async def verify_claim(ctx, claim):
    supporting, contradicting = await ctx.parallel(
        ctx.search_supporting_evidence(claim),
        ctx.search_counter_evidence(claim),
    )

    sources = ctx.deduplicate_by_origin(
        supporting + contradicting
    )

    return await ctx.assess_claim(
        claim=claim,
        evidence=sources,
    )
```

単に検索結果数を比較するのではなく、一次情報源、情報の独立性、観測条件、発行時点などを評価する必要があります。

## 14. セキュリティと本番運用

検索システムで生成コードを実行する場合、従来のAgentic Searchにはないリスクが発生します。特に、エンタープライズ検索ではアクセス制御とデータ漏洩への対策が必要です。

### 14.1 リスクと対策

| リスク | 対策 |
|---|---|
| 任意コード実行 | 隔離されたサンドボックス |
| 無限ループ | 実行時間・命令数の制限 |
| 大量API呼び出し | API回数・並列度の上限 |
| データの過剰取得 | 最大行数・取得バイト数の制限 |
| 権限の逸脱 | 全プリミティブで実行主体の権限を検証 |
| SQLインジェクション | パラメータ化・制限付きクエリ |
| データの外部送信 | ネットワークアクセスの制限 |
| 間接プロンプトインジェクション | 検索データと実行命令の分離 |
| 検索スキルの汚染 | スキル登録前の検証・レビュー |
| 不正な結果キャッシュ | テナント・権限・データ版ごとの分離 |
| 検索予算の超過 | ランタイムによる強制停止 |

### 14.2 実行環境の設計

```mermaid
flowchart TD
    C[Generated Code] --> P
    subgraph S[Isolated Sandbox]
        P[Restricted Python / IR Runtime] --> SDK[Allowlisted Search SDK]
    end
    SDK --> G[Authorization / Search Gateway]
    G --> D[(Data Sources)]
```

生成コードにはデータベースの認証情報を渡さず、許可されたSDKとGatewayを経由させます。

PythonのASTを検証して禁止構文を排除するだけでは、安全な実行環境にはなりません。コンテナ、マイクロVM、WebAssemblyなどによる実行隔離に加え、検索API側の認証・認可・実行予算の強制が必要です。

特に重要な原則は、**検索ポリシーはAIが生成するが、セキュリティポリシーはAIが変更できない**ことです。

### 14.3 Observability

検索プログラムの実行履歴をOpenTelemetryなどでトレースします。

```text
search_task
├── analyze_objective
├── generate_policy
├── validate_policy
├── execute_policy
│   ├── keyword_search
│   ├── vector_search
│   ├── deduplicate
│   ├── rerank
│   ├── extract
│   └── verify
├── evaluate_coverage
├── repair_policy
└── generate_answer
```

各処理について、入力と出力の識別子、検索候補数、処理時間、コスト、使用したモデル、検索ポリシーのバージョン、データスナップショット、終了理由などを記録します。

コードを保存するだけでは完全な再現性は得られません。検索インデックスや検索モデルが更新されるため、厳密な再現が必要な場合は取得結果や実行時点のデータ版も保持します。

## 15. コストとレイテンシの考察

従来のAgentic Searchでは、検索APIを呼び出すたびにLLMによる推論が発生することがあります。一方、CaSPでは、一度のコード生成で複数の検索APIを並列実行し、検索結果の加工も行うことができます。

```mermaid
flowchart LR
    subgraph A[Sequential Agentic Search]
        direction LR
        L1[LLM] --> S1[Search] --> L2[LLM] --> S2[Search] --> L3[LLM] --> S3[Search]
    end
    subgraph B[Code as Search Policies]
        direction LR
        C[Code Generation] --> Q1[Search 1]
        C --> Q2[Search 2]
        C --> Q3[Search 3]
        Q1 --> F[Filter / Aggregate]
        Q2 --> F
        Q3 --> F
    end
```

コード生成の追加コストはありますが、LLMとの往復や検索の待機時間を削減できる可能性があります。

### 15.1 検索レイテンシの試算

逐次的なFunction Callingと検索プログラムの一括実行を、単純化したレイテンシモデルで比較します。前のレポートに掲載したインタラクティブなシミュレーターは、Markdownで再現できるように、数式・計算例・Pythonコードに置き換えています。

| パラメータ | 記号 | 仮定値 |
|---|---|---:|
| 検索APIの呼び出し回数 | $N$ | 12回 |
| 逐次LLM推論時間 | $t_l$ | 2秒 |
| 検索APIの応答時間 | $t_s$ | 0.8秒 |
| プログラム生成時間 | $t_g$ | 5秒 |
| 検索の最大並列数 | $P$ | 4 |
| 実行オーバーヘッド | $t_o$ | 0.5秒 |

$$
T_{sequential}=N(t_l+t_s)
$$

$$
T_{programmatic}=t_g+\left\lceil\frac{N}{P}\right\rceil t_s+t_o
$$

| 方式 | 試算結果 |
|---|---:|
| 逐次Agentic Search | 33.6秒 |
| Code as Search Policies | 7.9秒 |
| 高速化率 | 約4.25倍 |

```python
from math import ceil

calls = 12
llm_time = 2.0
search_time = 0.8
code_time = 5.0
parallelism = 4
overhead = 0.5

sequential = calls * (llm_time + search_time)
programmatic = (
    code_time
    + ceil(calls / parallelism) * search_time
    + overhead
)

print(f"Sequential: {sequential:.1f}s")
print(f"Programmatic: {programmatic:.1f}s")
print(f"Speedup: {sequential / programmatic:.2f}x")
```

これは仮定に基づく試算であり、実測値ではありません。すべての検索が独立していると仮定し、最終回答生成時間、再計画、レート制限は含めていません。

CaSPは特に、多数の検索対象が存在するWide Searchや、複数のデータ処理が必要な検索で効果を発揮すると考えられます。逆に、1回の検索で解決できる問題では、コード生成のオーバーヘッドの方が大きくなる可能性があります。

したがって、検索目的に応じて方式を切り替えるルーターが必要です。

## 16. 評価方法

CaSPは、検索精度だけでなく、生成された検索プログラムそのものの品質を評価する必要があります。

### 16.1 評価指標

| 評価軸 | 指標 |
|---|---|
| Retrieval Quality | Recall@K、Precision@K、nDCG、MRR |
| Task Success | 検索目的達成率、回答正解率 |
| Completeness | 必要な情報の網羅率 |
| Evidence Quality | 証拠支持率、引用正確性 |
| Freshness | 最新版・有効版の取得率 |
| Program Correctness | 構文・型・実行成功率 |
| Policy Efficiency | API呼び出し回数、LLM推論回数 |
| Cost Efficiency | タスク当たりの実行コスト |
| Latency | P50、P95、P99 |
| Robustness | エラー・情報欠損からの回復率 |
| Generalization | 未知の検索目的への適応能力 |
| Reusability | 検索スキルの再利用率 |
| Security | 権限違反・データ漏洩・予算違反率 |
| Reproducibility | 同一条件における結果の再現性 |

### 16.2 比較実験

少なくとも以下の6方式と提案方式を比較することを提案します。

| Baseline | 検索方式 |
|---|---|
| B1 | Single-shot RAG |
| B2 | Multi-query RAG |
| B3 | ReAct型Agentic Search |
| B4 | 細粒度Tool Calling型Agentic Search |
| B5 | One-shot Code Generation |
| B6 | Incremental Code Generation |
| Proposed | Hierarchical + Reactive + Skill Library |

重要なのは、同一の検索インデックス、同一のLLM、同一の検索プリミティブ、同一の実行予算で比較することです。

検索品質が改善したとしても、それが検索エンジンの変更によるものなのか、コード生成によるものなのか、検索APIの細粒度化によるものなのかを区別する必要があります。

### 16.3 Ablation Study

以下の機能を一つずつ除去し、その影響を測定します。

| 除去する機能 | 検証する仮説 |
|---|---|
| Persistent Workspace | 検索候補の保持は再検索を減らすか |
| Parallel Execution | 並列化はレイテンシを改善するか |
| Dynamic Reranking | 目的別ランキングは精度を改善するか |
| Reactive Policy | 条件分岐は検索成功率を改善するか |
| Hierarchical Generation | 階層的生成は複雑な検索に有効か |
| Skill Library | スキル再利用はコストを削減するか |
| Policy Compiler | コンパイル最適化は実行効率を改善するか |
| Counter-evidence Search | 反証検索は事実誤認を減らすか |

### 16.4 ベンチマーク

| ベンチマーク | 評価対象 |
|---|---|
| [BEIR](https://arxiv.org/abs/2104.08663) | 検索性能の汎化 |
| [HotpotQA](https://hotpotqa.github.io/) | マルチホップ検索 |
| [BrowseComp](https://openai.com/index/browsecomp/) | 難易度の高いWeb検索 |
| BrowseComp-Plus | 検索基盤を統制した深い検索の評価 |
| DeepSearchQA | 複数の正解を持つ網羅的な検索 |
| WideSearch | 多数の対象や属性を収集する検索 |
| InfoSeek-Eval | エージェントによる情報探索 |

エンタープライズやロボティクス向けに利用する場合には、これらに加えて、権限管理、時系列、バージョン管理、業務規則を含む独自ベンチマークが必要です。

## 17. 実装技術の選定

### 17.1 推奨技術スタック

| レイヤー | 技術候補 |
|---|---|
| LLM | GPT、Claude、その他のコード生成モデル |
| Agent Framework | LangGraph、OpenAI Agents SDK |
| Policy Generation | Structured Outputs、CodeAct、Programmatic Tool Calling |
| Policy Definition | Pydantic、JSON Schema |
| DSL / Parser | Python AST、Lark |
| Sandbox | gVisor、Firecracker、WebAssembly |
| Execution Engine | asyncio、DAG Executor |
| Full-text Search | OpenSearch、Elasticsearch |
| Vector Search | Qdrant、pgvector、Milvus |
| Graph Search | Neo4j、RDF/SPARQL基盤 |
| Structured Search | PostgreSQL、BigQuery、Snowflake |
| Search Composition | PyTerrier、自作Search SDK |
| Policy Optimization | DSPy、独自の評価・最適化基盤 |
| State Management | Redis、PostgreSQL |
| Evidence Storage | Object Storage、PostgreSQL |
| Observability | OpenTelemetry、Langfuse |
| Evaluation | pytest、検索評価ライブラリ、独自Eval |

これらすべてを導入する必要はありません。最初のPoCでは、既存検索API、Pythonランタイム、LLM、Pydantic、検索結果の保持機能があれば検証可能です。ただし、生成コードを実行するPoCでも、適切な実行隔離と権限制御は必要です。

### 17.2 推奨する開発フェーズ

| フェーズ | 内容 | 目的 |
|---|---|---|
| Phase 1: Programmatic Search | 既存の検索APIをPython SDK化し、AIが複数の検索処理をコードとして生成する。 | コード生成型検索の有効性の確認 |
| Phase 2: Composable Search Primitives | 検索、フィルタ、再ランキング、抽出、JOINなどを個別のAPIとして公開する。 | 検索アルゴリズムの動的構築 |
| Phase 3: Reactive Search Runtime | Workspace、条件分岐、予算管理、追加検索、エラーからの回復を実装する。 | 複雑な検索タスクへの対応 |
| Phase 4: Search Policy Compiler | 型付きIR、静的解析、権限制御、並列化、コストベース最適化を導入する。 | 本番運用に必要な信頼性と効率 |
| Phase 5: Search Policy Factory | 検索スキルを蓄積し、評価データと検索失敗ログに基づいて改善する。 | 検索戦略の継続的な進化 |

初期段階から独自DSLやコンパイラを作り込むのではなく、まず既存の検索APIを利用して、コード生成による検索戦略の柔軟性が実際に検索品質を改善するかを確認するのが合理的です。

## 18. ロボティクスAI・物理AIへの応用

CaSPは一般的なWeb検索だけでなく、ロボティクスAIや物理AIが業務システムから情報を取得するための知的データ基盤としても有望です。

例えば、数千〜数万台のロボットが、クラウド上の業務システムやドキュメントを検索しながら業務を実行するシステムを考えます。

各ロボットが単純なRAGを利用するだけでは、現在の作業、機種、設備状態、業務ルール、作業権限に応じた適切な情報検索を実現することが困難です。

### 18.1 Code as PoliciesとCode as Search Policiesの統合

```mermaid
flowchart TD
    A[Task Agent / LLM] --> C[Code as Policies]
    A --> S[Code as Search Policies]
    C --> R[Robot Runtime / Safety Controller]
    S --> Q[Search Runtime / Access Controller]
    R --> P
    Q --> I
    subgraph P[Physical World]
        direction LR
        P1[Camera / Sensor]
        P2[Equipment / Objects]
        P3[Actuator / Environment]
    end
    subgraph I[Information World]
        direction LR
        I1[Manuals / Procedures]
        I2[Business Data / Logs]
        I3[Knowledge Graph]
    end
    P --> T[Shared Task State / Feedback]
    I --> T
    T -.-> A
```

物理世界での制御と情報空間での検索を分離しつつ、相互に連携させます。

- Code as Policiesは物理世界で何をするかを決定する。
- Code as Search Policiesは、その行動に必要な知識をどのように取得するかを決定する。

### 18.2 具体例：設備メンテナンスロボット

ロボットが設備の異常を発見したとします。検索ポリシーは、以下のような処理を生成できます。

```python
async def investigate_equipment(
    ctx,
    equipment_id,
    error_code,
    sensor_state,
):
    equipment = await ctx.assets.get(
        equipment_id
    )

    manuals, incidents, parts = await ctx.parallel(
        ctx.search_valid_manuals(
            model=equipment.model
        ),
        ctx.search_incident_history(
            model=equipment.model,
            error_code=error_code,
        ),
        ctx.search_parts_inventory(
            equipment_id=equipment_id
        ),
    )

    relevant_sections = ctx.grep(
        manuals,
        pattern=error_code,
    )

    evidence = await ctx.extract(
        relevant_sections,
        schema=TroubleshootingSpecification,
    )

    return ctx.build_grounded_result(
        evidence=evidence,
        related_incidents=incidents,
        available_parts=parts,
        observed_state=sensor_state,
    )
```

取得した情報を、ロボットの行動計画を生成するCode as Policies側に提供します。

ただし、検索されたマニュアルや生成された行動プログラムを安全上の唯一の根拠にするべきではありません。物理的な動作の実行可否は、独立した安全制御、設備状態、作業権限、必要な人間の承認によって判断します。

### 18.3 大規模ロボット群での価値

数千〜数万台のロボットを運用する場合、以下の機能が特に重要になります。

| 機能 | 提供価値 |
|---|---|
| Search Skillの共有 | 同一業務の検索戦略を複数ロボットで再利用 |
| Policy Versioning | 検索戦略の一括更新とロールバック |
| Centralized Search Gateway | アクセス権限と検索負荷の集中管理 |
| Context-aware Retrieval | ロボットの状態や現在の作業に適応 |
| Evidence Validation | 古い手順や誤った情報の利用を抑制 |
| Fleet-level Learning | 各ロボットの検索失敗を基盤の改善に活用 |

これにより、ロボットごとに検索システムを実装するのではなく、共通の検索基盤上で業務や環境に応じた検索ポリシーを生成できます。

## 19. Code as Search Policiesの技術的課題と研究テーマ

既存のSearch as CodeやProgrammatic Search Agentを踏まえると、単にAIが検索APIを呼び出すPythonコードを生成するだけでは、研究としての新規性は限定的です。

さらに発展させるなら、以下の領域に技術的・学術的な価値があると考えます。

| 研究テーマ | 研究課題 |
|---|---|
| Search Policy Synthesis | 検索目的から正しいプログラムを生成できるか |
| Adaptive Search Policy | 観測結果に応じた検索戦略の自動適応 |
| Hierarchical Search Policy | 複雑な検索目的の階層的な関数生成 |
| Search Policy Compilation | 意味的な検索処理を含む実行計画の最適化 |
| Search Policy Verification | 生成プログラムの目的適合性の検証 |
| Search Policy Learning | 過去の検索経験から検索スキルを改善 |
| Search Primitive Discovery | どの粒度の検索APIが最適か |
| Search Policy Transfer | 異なる検索基盤や業務領域への汎化 |
| Evidence-aware Programming | 証拠の品質や矛盾をプログラムで扱う |
| Temporal Search Policies | 時間によって変化する知識の探索 |
| Budget-aware Search | 費用対効果に応じた探索戦略の生成 |
| Multi-agent Search Programming | 複数エージェントによる検索ポリシーの協調生成 |
| Search API Co-evolution | 検索APIと検索ポリシーの共進化 |
| Embodied Information Retrieval | 物理環境の観測と情報検索の統合 |

特に独自性と実用性を兼ね備えていると考えるのは、Search Policy Compiler、Search Policy Learning、Search API Co-evolutionの3領域です。

### 19.1 Search APIとSearch Policyの共進化

検索APIは、従来、人間のエンジニアが検索ユースケースを想定して設計していました。

しかし、AIが検索プログラムを大量に生成するのであれば、生成プログラムの統計から検索APIそのものを改善できます。例えば、次のような現象を分析します。

| 観測される現象 | 改善案 |
|---|---|
| 同一のAPIの組み合わせが頻出する | 新しい高レベルプリミティブを作る |
| 生成コードが頻繁に型エラーになる | APIの型や説明を改善する |
| 大量の候補を取得して絞り込んでいる | 検索基盤にフィルタ機能を追加する |
| 同一文書が繰り返し取得される | Workspaceやキャッシュを改善する |
| 目的に合わないランキングが頻出する | 目的別ランキングAPIを作る |
| 取得された証拠が不十分で再検索される | 抽出・チャンク選択APIを改善する |

```mermaid
flowchart LR
    G[Search Policy Generator] --> E[Search Execution]
    E --> A[Failure / Trace Analysis]
    A --> F[Search API Factory]
    F --> G
```

この方向性は、PerplexityのSearch as Codeの技術報告でも、SDKや検索スキルの共同最適化という将来の研究方向として示されています。

本提案ではこれを、生成コードの実行トレース、検索品質評価、API利用パターンを利用した検索基盤の継続的開発ループとして具体化しています。

## 20. Agentic Searchの成熟度モデル

ここまでの内容を、検索システムの成熟度として整理します。

| レベル | 名称 | 内容 |
|---|---|---|
| L0 | Static Search | 人間がクエリを入力する |
| L1 | Retrieval-Augmented Generation | AIが検索結果を利用する |
| L2 | Agentic Search | AIが検索を繰り返す |
| L3 | Programmatic Search | AIが検索処理をプログラミングする |
| L4 | Adaptive Search Policies | AIが観測に応じて検索プログラムを制御する |
| L5 | Learning Search Policies | AIが検索戦略を蓄積・再利用・改善する |
| L6 | Self-improving Search Platform | 検索戦略と検索基盤を共同で改善する |

本レポートで提案する概念的な成熟度モデルであり、既存の標準規格ではありません。

2026年に登場したSearch as CodeやPSAは、概ねLevel 3からLevel 4に関連する技術と位置付けられます。Code as Policiesの思想をさらに深く取り入れることによって、Level 5、Level 6を目指す研究開発が可能になります。

## 21. 参考文献・技術資料

| 文献・技術資料 | 年 |
|---|---:|
| [Declarative Experimentation in Information Retrieval Using PyTerrier](https://eprints.gla.ac.uk/219369/) | 2020 |
| [Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753) | 2022 |
| [Code as Policies Project Page](https://code-as-policies.github.io/) | 2022 |
| [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) | 2022 |
| [Interleaving Retrieval with Chain-of-Thought Reasoning](https://arxiv.org/abs/2212.10509) | 2022 |
| [Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291) | 2023 |
| [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) | 2023 |
| [An LLM Compiler for Parallel Function Calling](https://arxiv.org/abs/2312.04511) | 2023 |
| [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030) | 2024 |
| [Introducing Advanced Tool Use for Claude](https://www.anthropic.com/research/advanced-tool-use) | 2025 |
| [Improved Web Search with Dynamic Filtering](https://claude.com/resources/articles/improved-web-search-with-dynamic-filtering) | 2026 |
| [Rethinking Search as Code Generation](https://research.perplexity.ai/articles/rethinking-search-as-code-generation) | 2026 |
| [Programmatic Search Agents: Extending Agentic Search Beyond Query Reformulation](https://arxiv.org/abs/2610.06689) | 2026 |
| [OpenAI Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling) | 公式資料 |
| [Anthropic Programmatic Tool Calling](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling) | 公式資料 |
| [Mistral Agentic Search](https://docs.mistral.ai/studio/search/agentic-search) | 公式資料 |

## 22. 結論

Code as PoliciesをAgentic Searchに応用するという発想は、検索システムの今後の発展を考えるうえで重要です。

従来の検索システムでは、人間が検索アルゴリズムを設計し、AIはその検索アルゴリズムを利用していました。しかし、検索プリミティブを十分な粒度で公開し、安全な実行環境を提供することで、AI自身が検索アルゴリズムを生成することが可能になります。

そのためには、以下の7つの設計原則が重要です。

1. **Search as Primitives**：検索システムを構成可能なプリミティブとして公開する。
2. **Search as Programs**：検索目的に応じて検索プログラムを生成する。
3. **Search as Policies**：検索結果や環境に応じて検索行動を動的に制御する。
4. **Search as Compilation**：検索プログラムを解析・検証・最適化する。
5. **Search as Evidence**：検索結果を出典付きの証拠として管理する。
6. **Search as Skills**：成功した検索戦略を蓄積し、再利用する。
7. **Search as Evolution**：検索戦略と検索基盤を継続的に改善する。

今回の調査では、検索プログラムの動的生成そのものは、既にPerplexityのSearch as CodeやProgrammatic Search Agentで研究・実装されていることを紹介しました。一方、本レポートで提案した階層的ポリシー生成、検索コンパイラ、スキルのライフサイクル管理、物理AIとの統合は、それらを発展させるための設計提案であり、統合システムとしての性能は今後の実証が必要です。

最終的に目指すべきものは、単なるAI向けの検索エンジンではありません。

**AIが検索アプリケーションをオンデマンドで開発し、実行し、評価し、改善するためのProgrammable Search Platformです。**

ロボティクスAIがCode as Policiesによって物理世界での行動をプログラミングするように、Agentic SearchはCode as Search Policiesによって情報空間での探索行動をプログラミングする。

この二つを統合することで、物理世界と情報世界の双方を、AIが目的に応じて探索・利用するための共通アーキテクチャを構築できると考えます。
