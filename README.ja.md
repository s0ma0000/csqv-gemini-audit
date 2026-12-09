[English](README.md) | **日本語**

# 事前登録と独立検証に基づく大規模可変半径円充填（`csqv`）の事例研究

![Gemini（Neon）が作った説明用アニメーション](outputs/figures/hero_3step_en.gif)

Gemini（Neon）が作った説明用アニメーション：円を 1 個足して全体を動かすと、半径の合計が増える

単位正方形 $[-0.5, 0.5]^2$ に $N$ 個の可変半径の円を重なりなく配置し、半径の合計 $\sum_{i=1}^N r_i$ を最大化する最適化問題（Packomania 記号 `csqv`）を対象に、**LLM 支援の最適化結果を、事前登録・コード凍結・独立検証でどこまで信頼できるものにできるか**を検証したコード・事前登録文書・集計結果・図表の公開用パッケージです。

> **重要な注記（座標とステータスについて）**
> - **審査待ちで座標は非公開。審査の後に公開予定。** 本リポジトリには投稿済み 26 件の座標ファイル（`.pck` / `.zip` / `(a′)`）および第三者の座標データ（`data/`）を含めていません。
> - 26 件は `2026-12-05` に Packomania へ提出済みで、現在は**審査待ち**です。審査待ちの列には先着提出が存在するため、表に受理されるまで「新記録」とは断定せず、**「投稿時点で公開されている記録（Packomania `2026-11-17` 版および Audrey Hillenbrand 氏の `2026-12-01` 公開版）を上回る候補」**として記述しています。

---

## 1. 何をしたか（概要）

1. **公式表の厳密監査（G0〜G1）**: Packomania `csqv`（`2026-11-17` 版、全 5,112 行）を監査し、連続非単調行 127 行、HTML 和と 12 桁ファイル厳密和の不一致（4,599 行・最大 `8.7e-11`）、および 12 桁固定小数点形式での無縮小厳密合格率（`0.137%`、$N > 100$ は `0%`）を確認しました（`outputs/g0_summary.json`）。これらは座標を 12 桁に丸めて保存したことによる 10⁻¹¹ 程度のずれで、記録の誤りではありません。私たちが提出するファイルの精度を決めるために調べたものです。
2. **事前登録・ホールドアウト対照実験（G3）**: 判定基準・探索対象・実行順序を事前に固定し（`docs/preregistration.md`）、`dev` 8 行のみで 8 変種を開発したうえで最良変種（`Arm1`: `v6_mech_slp_rescue`）を凍結。未見の `eval` 15 行（各 60 秒・交互順）で固定基準法 `Arm0′` と 1 回限り比較した結果、**`12 / 15` 勝（片側符号検定 $p = 576/32768 \approx 0.0176$、合格下限ちょうど；事後の別シードでは `10〜12 / 15`）** となりました（`outputs/g3_eval_15rows_results.json`, `outputs/exp2_eval_multiseed_results.json`）。事後の切り分け分析では、平均利得の **81.2%** が収束安定化（CCP-SLP 救済）、**18.8%** が局所解脱出によるものでした（`outputs/exp1_eval_ablation_arm0p_slp.json`）。
3. **仮説の事前登録検証（G5 第 2 ラウンド）**: 「理論曲線からの下側残差が大きい行を狙えば当たり率が上がる」という仮説を、未試行 $N \in [501, 1500]$ から **狙い撃ち 45 行 vs 無作為 45 行**（各 60 秒・交互順）の事前登録比較で検証した結果、**`0 / 45` 対 `2 / 45`（フィッシャー正確検定 両側 $p = 0.4944$）** となり、**事前登録した判定基準で、仮説は支持されませんでした（狙い撃ちの当たりは、無作為を上回りませんでした）**（`outputs/g5_round2_comparison.json`）。一方、最後の 2 件（`N = 567, 856`）はこの無作為群から得られました。
4. **公開記録超過候補 26 件の二重厳密検証と独立検証**: $N = 567 \sim 1397$ の 26 件すべてについて、50 桁縮小成果物 `(a′)` から 30 桁に切り捨てた `.pck` ファイルを作成し、**有理数 `fractions.Fraction` と 80 桁多倍長 `mpmath` の 2 実装一致・無縮小・重なりゼロ・すき間が 3×10⁻¹² 未満の組を接触として数え、その数が 3N 以上**であることを確認したうえ、別 AI（Claude 側）による独立検証（135 ファイル数値不一致 **0 件**・投稿 26 行全件検証済）を経て投稿しました（`SUBMISSION_26_HASHES.md`, `outputs/g5_indep_verify_manifest.json`）。提出した 26 件は、すべて Packomania の表（2026-11-17 版）で公開されている配置から出発しています（Jean-René Denoual 氏の配置が 19 件、Audrey Hillenbrand 氏の配置が 7 件）。18 件は同じ N の配置から、8 件は N−1 個の配置に円を 1 個足してから始めました。配置を公開してくださったお二人に感謝します。
5. **誤りの記録の公開**: 数値の正しさは検証器で守られた一方、文章・実装・手順・出典確認・監督側（人間＋助言 AI）で発生した **誤り全 8 件（Gemini 側 6 件・両方 1 件・監督側 1 件）** を隠さず記録・修正しています（`docs/related_work.md` 第 3.3 節）。

---

## 2. リポジトリ構成

| パス | 内容 |
|---|---|
| `src/` | 厳密検証器（`verifier_fractions.py`, `verifier_mpmath.py`）、最適化ソルバ、監査・実験・作図スクリプト |
| `tests/` | 検証器・ソルバ・監査ロジック・図描画ゲートの単体テスト（外部データ不要、22 テスト） |
| `docs/preregistration.md` | 事前登録文書（第 1〜10 節：主判定基準・補遺・投稿状態記録） |
| `docs/related_work.md` | 先行研究調査（Sander `arXiv:2609.05093v1` PDF 精読比較表・誤り全 8 件の記録を含む） |
| `outputs/*.json` | 監査・対照実験・アブレーション・多シード・第 2 ラウンド・26 行検証・図マニフェストの集計 JSON（座標非含有） |
| `outputs/figures/` | 視覚資料 ①〜④（詳報版 `gc_01`〜`gc_04`、SNS／記事向けミニマル版 `sns_01`〜`sns_04`、冒頭用アニメ `hero_3step_en.gif`・`hero_toy_demo.gif`） |
| `SUBMISSION_26_HASHES.md` | Packomania 投稿済み 26 ファイルのファイル名・SHA-256・半径和・接触数一覧（座標なし） |
| `EXTERNAL_DATA.md` | 外部データ（Packomania・Hillenbrand 公開 CSV）の取得手順と照合用 SHA-256 一覧 |
| `README.ja.md` | 日本語版 README（本ファイル） |
| `LICENSE` | デュアルライセンス（コード: MIT / 文書・図・集計結果: CC BY 4.0） |
| `.python-version` | 推奨 Python バージョン指定（`3.13`） |

---

## 3. 再現の手順

### 3.1 環境構築（`uv` 推奨・Python 3.13）

`.python-version` で Python `3.13` を指定しています。

```bash
uv sync
```

### 3.2 外部データなしで今すぐ実行できる検証・作図

単体テストおよび図 ①〜④（詳報版・ミニマル版）の再生成は、`data/` なしで実行できます。

```bash
# 単体テスト（検証器・ソルバ・監査ロジック・図描画ゲート 22 件）
uv run --python 3.13 pytest -q

# 図 ①〜④（詳報版：自作トイ GIF + 4 枚の PNG）の再生成
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_gemini_challenge_visuals

# 図 ①〜④（SNS・note 向けミニマル版：自作トイ GIF + 4 枚の PNG）の再生成
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_sns_visuals

# 冒頭用アニメーション GIF（hero_3step_en.gif / hero_toy_demo.gif）の再生成
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_hero_3step_gif
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_hero_gif
```

### 3.3 外部データを用いる完全再現（G0 監査・探索・$R(N)$ 分析）

- `src/` のうち **外部データ（`data/`）がないと動かないスクリプトが 25 本**あります（`g0_audit_csqv.py`, `g1_calibrate.py`, `stage_c_rn_refined.py`, `g2_*`, `g3_*`, `g5_*`, 探索・診断・提出物生成スクリプト群）。取得 URL・配置先・SHA-256 照合手順は **`EXTERNAL_DATA.md`** を参照してください。
- **再現範囲の限定について**: 公開データだけを使って探索をやり直しても、投稿したものと同じ配置が出るかは確かめていません（時間制限ベースの探索・計算機環境・乱数および浮動小数点演算の微小差により別解に収束する可能性があります）。

---

## 4. 公開版での編集箇所と外部参照値について

### 4.1 公開版で一部を伏せたファイル一覧

座標および連絡先メールアドレスの直接掲載を避けるため、公開版では以下のファイルの一部を取り除く・置換する編集を行っています。**ハッシュ台帳（`outputs/g2_hashes.json` および非公開の実験ログ台帳）に記録されているのは元のハッシュです。**

| ファイル | 元の SHA-256（台帳記録値） | 公開版の SHA-256 | 公開版での編集内容 |
|---|---|---|---|
| `outputs/g2_summary.json` | `e60373d4ad4b8c3681e9fe2ca43f862b87b1023978199389a7edce961de97d64` | `f15f0d4ae085f8b86694586da1c08bd8aa1f7b1a021b21070422080524335f90` | G2 試験運転 3 行（`N = 501, 546, 603`）の `inserted_circle_50d` および `inserted_circle_12d`（`x, y, r`）を削除。半径の和などの集計値はすべて保持 |
| `src/g5_rebuild_submission.py` | `7ac1964bebd3caf0decb84cbb069441b9a130efef10b4d3cbd501e9a1e8e24a5` | `41068de4a8fe00c4788199b2ac5a3b7176276f80aaecb9cca6fae956e3a770ee` | メール下書きテンプレート内（L299〜300）の投稿先メールアドレス 2 件を `<PACKOMANIA_MAINTAINER_EMAIL>` に置換 |

### 4.2 外部参照値（比較用の半径の和）の同梱と出典

`outputs/*.json` には実験結果の比較・検証のため、以下の一次公開源に由来する**半径の和の一部（254 個の $N$）**を出典付きで含めています（第三者の座標データ自体は含めていません）。

- **Packomania `csqv` 記録表**（Eckard Specht 氏管理、`2026-11-17` 更新版）: https://www.packomania.com/csqv/csqv.html
- **Audrey Hillenbrand 氏 公開集計表**（`2026-12-01` 版、`Audrey-makes/Circles-in-a-Square` commit `81b80a11fa14f7d79f42d6b933c5b018fcfdec1b`）: https://github.com/Audrey-makes/Circles-in-a-Square

---

## 5. Gemini Challenge に関する但し書き

※本リポジトリおよび関連成果物は個人の見解・個人研究であり、Google の公式見解ではありません。本活動は Google AI 学生アンバサダープログラムの一環として取り組んだものです。
- 公式ブログ: https://sites.google.com/qutori.jp/gemini-student-community/

---

## 6. ライセンス

- **コード**（`src/`, `tests/`, `pyproject.toml`, `uv.lock`, `.python-version`）: **MIT License**
- **文書・図表・集計データ**（`docs/`, `outputs/`, `README.md`, `README.ja.md`, `SUBMISSION_26_HASHES.md`, `EXTERNAL_DATA.md`）: **CC BY 4.0**

詳細は [LICENSE](LICENSE) を参照してください。
