# フェーズ L: 先行研究の調査（一次情報ベース）

- **作成日**: 2026-12-05
- **位置づけ**: arXiv 事例研究論文（主題:「LLM を使った最適化の結果を、事前登録と独立検証でどこまで信頼できるものにできるか」、副題:「単調性が成り立つ行で、既知の公開記録を上回る更新候補を得たこと」）のためのフェーズ L 成果物。
- **凡例**: 本書では各主張に `[事実:出典]`、`[推定]`、`[意見]` のいずれかを付記し、すべての参照に **URL・日付・一次/二次区分** を記載する。数値は一次情報およびリポジトリ内の保存済み成果物から転記し、記憶からは記述しない。他者座標は一切掲載せず、更新候補については「既知の公開記録を上回る候補」と記述して世界的優先権は主張しない。

---

## 1. 可変半径の円を正方形に詰めて半径和を最大化する問題（`csqv`）の既存手法と既知の結果

単位正方形内に重なりなく $N$ 個の可変半径の円を配置し、半径和 $\sum_{i=1}^N r_i$ を最大化する問題（Packomania 記号 `csqv`）は、小規模 $N$（主に $N \le 50$、特に $N = 26, 32$）を対象とする査読論文・arXiv 論文群と、大規模 $N$（$N = 500 \sim 10000$）を扱う Packomania コミュニティ実装群に大きく二分されている [事実:Packomania `csqv` 2026-11-17 版; arXiv:2506.13131; arXiv:2601.05943]。

### 表 1: `csqv`（正方形内可変円の半径和最大化）および近縁円充填の既存手法・既知結果・検証水準

| 手法・システム名（著者） | 主な手法の概要 | 確認された代表結果（`csqv` 半径和） | 検証の水準（厳密 / 数値のみ） | 扱った $N$ の範囲 | 出典 URL・日付・一次/二次 |
|---|---|---|---|---|---|
| **Packomania `csqv` データベース**（Eckard Specht） | 記録集約データベースおよび独自プログラム `csqv`・多分散空隙検出（接触グラフ＋デカルトの円定理＋配置ジャンプ）[事実:Specht 2015; `data/raw/csqv.html`] | 全 5,112 行集約（`2026-11-17` 版）。例: $N=26: 2.635983084919$、$N=32: 2.939572771205$、$N=500: 11.908055961830$、$N=1000: 16.878187242305$、$N=5000: 37.863296330712$ [事実:`outputs/audit_csqv_table.csv`] | **数値のみ（12 桁固定小数点）**。提出規定 `hints.html` は接触許容 `< 3e-12`・`≥ 3N` 接触を要求。厳密有理数証明書は非公開（`is_proven_bold = 0/5112`；G0 監査では $N > 100$ の厳密縮小合格率 `0%`）[事実:`data/raw/hints.html`; `outputs/g0_summary.json`] | $N = 1 \sim 5000$ 連続完備、一部 $N \le 10000$（計 5,112 行）[事実:`outputs/g0_summary.json`] | https://www.packomania.com/csqv/csqv.html （2026-11-17 更新、**一次**）、https://www.packomania.com/hints.html （2026-12-05 取得、**一次**）、https://doi.org/10.1098/rspa.2015.0421 （2015、**一次**） |
| **Friedman "Circles in Squares"**（Erich Friedman） | 既知最良配置の収集・公開表（`cirRsqu`）[事実:Friedman Web] | 初期の標準記録表を提供（Packomania `csqv` 参照 `[3]`）[事実:`data/raw/csqv.html`] | **数値のみ**（図と小数表示が中心；厳密証明付きは極小 $N$ のみ）[推定] | 主に小規模 $N$（$N \le 50$ 中心）[事実:`data/raw/csqv.html`] | https://erich-friedman.github.io/packing/cirRsqu/ （継続更新、**一次**） |
| **Cantrell（sci.math 2011/12）**（David W. Cantrell） | 数値最適化による初期 `csqv` 記録群 [事実:`data/raw/csqv.html`] | Packomania `2026-11-17` 版でも $N=2$ (`0.585786437626`) 等 37 行で記録保持（`[1]`）[事実:`outputs/audit_csqv_table.csv`] | **数値のみ（12 桁収録）**[事実:`outputs/g0_coord_audit.csv`] | $N = 2 \sim 90$（現保持 37 行）[事実:`outputs/audit_csqv_table.csv`] | https://www.packomania.com/csqv/csqv.html#References (`[1]`, 2011–2012、**一次**記録表内参照) |
| **SCIP / FICO Xpress 汎用大域 NLP**（Berthold, Kamp, Mexi, Pokutta, Pólik） | 問題固有の改造なしに、標準的非線形計画（NLP）モデルを空間分枝限定法付き大域ソルバ（オープンソース SCIP・商用 FICO Xpress）へ直接投入 [事実:arXiv:2601.05943; arXiv:2605.04850] | $N=26$ で $2.63598+$、$N=32$ で $2.93957$（Packomania `2026-11-17` 版で Pokutta `[7]` が $N=32: 2.939572771205$ を保持）[事実:arXiv:2605.04850; `outputs/audit_csqv_table.csv`] | **数値検証（標準 NLP 許容＋高精度検証）**；商用・オープンソース大域ソルバの収束許容に依存し、有理数厳密証明の有無は事例別（詳細確認は本文精読要）[推定] | 主に AlphaEvolve ベンチマーク規模（$N=26, 32$ 等の小規模）[事実:arXiv:2601.05943] | https://arxiv.org/abs/2601.05943 （v1: 2026-01-09, v2: 2026-01-15、**一次**）、https://arxiv.org/abs/2605.04850 （v1: 2026-05-06, v2: 2026-11-20、**一次**）、https://www.pokutta.com/blog/not-every-discovery-needs-an-llm/ （2026-04、**一次**ブログ） |
| **Policy-Based Optimization (`pbo`)**（Jonathan Viquerat） | 単一段階方策勾配を進化戦略とみなす並列ブラックボックス最適化 [事実:GitHub `jviquerat/pbo`] | Packomania `csqv` 参照 `[9]` に記載（2025）[事実:`data/raw/csqv.html`] | **数値のみ**（浮動小数点評価）[事実:GitHub `jviquerat/pbo`] | 小規模 $N$ [推定] | https://github.com/jviquerat/pbo/ （2025、**一次**） |
| **`circle-packing-sota`**（Jason Liang） | 自己改善型 AI エージェントによる Python ソルバ群（Eppstein 2016 固定中心 LP・SLP-KKT / DCCP・SLSQP・閾値受理付き単調ベースンホッピングの 15 ソルバ・ポートフォリオ）[事実:GitHub `jasonzliang/circle-packing-sota` README] | Packomania `2026-11-17` 版で 154 行を保持（`[11]`、例: $N=50: 3.691712400814$、$N=100: 5.264237427963$）。リポジトリ内では `N=1..500` 完備＋`N=501..10000` 疎な 84 点の計 583 件を公開（`2026-10-05` 基準で 472 勝）[事実:`outputs/audit_csqv_table.csv`; GitHub `sota/README.md`] | **厳密有理数（リポジトリ内：許容ゼロ＋`3N` 接触）**；Packomania 収録版は 12 桁丸め [事実:GitHub `sota/README.md`; `outputs/g0_coord_audit.csv`] | リポジトリ公開: $N = 1 \sim 500$（連続）および $501 \sim 10000$（疎な 84 点、計 583 点）[事実:GitHub `sota/README.md`] | https://github.com/jasonzliang/circle-packing-sota/ （最終 push 2026-11-28、**一次**） |
| **`csqv-circle-packing`**（Arnold Castro） | 人間指示＋Claude Code Opus 4.8 による自己完結型 C++17 並列ソルバ（ペナルティ研磨＋厳密 LP 中心圧縮）[事実:GitHub `arnoldcastro5000/csqv-circle-packing` README] | Packomania `2026-11-17` 版で $N=105$ を保持（`[21]`）。リポジトリ `discoveries/` に 15 個の $N$ の配置を公開 [事実:`outputs/audit_csqv_table.csv`; GitHub tree] | **厳密（リポジトリ内：許容ゼロ独立検証）**；Packomania 収録版は 12 桁丸め [事実:GitHub README] | リポジトリ公開: $N \in \{84, 93\text{–}99, 118\text{–}121, 141\text{–}143\}$（計 15 点）[事実:GitHub tree] | https://github.com/arnoldcastro5000/csqv-circle-packing （最終 push 2026-09-24、**一次**） |
| **Jean-René Denoual (`[22]`)** | 非公開手法（Packomania へ私信提出；計算時間増大への言及のみ公開）[事実:`data/raw/csqv.html`] | Packomania `2026-11-17` 版の全 5,112 行中 **4,641 行（90.8%）** を保持（$N=1000, 5000, 9604$ および本研究 G2/G3・記録探索 10 行の全現記録）[事実:`outputs/audit_csqv_table.csv`] | **数値のみ（12 桁収録；提出時の検証手順は非公開）**[事実:`outputs/g0_coord_audit.csv`] | $N = 54 \sim 9604$（4,641 行）[事実:`outputs/audit_csqv_table.csv`] | https://www.packomania.com/csqv/csqv.html#References (`[22]`, 2026-09〜2026-11、**一次**記録表内参照) |
| **Audrey Hillenbrand (`[24]`)** | `Circles-in-a-Square` 公開リポジトリ＋Packomania 提出（`2026-11-04` に 335 件、`2026-12-01` に 5,029 件を公開・提出）[事実:GitHub `Audrey-makes/Circles-in-a-Square` README; `data/raw/pending-requests.html`] | Packomania `2026-11-17` 版で 233 行を保持（例: $N=500: 11.908055961830$）。GitHub `2026-12-01` 更新版では **5,029 配置**（うち 4,894 件が外部基準を `> 1e-6` 上回る）を公開 [事実:`outputs/audit_csqv_table.csv`; GitHub README] | **厳密（リポジトリ内：`VERIFICATION_SUMMARY.json` にて全 5,029 件の厳密実行可能性・有理数半径和を検証 PASS；接触数 `< 3e-12` は別計上）**；Packomania 収録版は 12 桁 [事実:GitHub `VERIFICATION_SUMMARY.json`, `data/RESULTS.csv`] | リポジトリ公開: $N = 111 \sim 10002$（5,029 点）[事実:GitHub tree] | https://github.com/Audrey-makes/Circles-in-a-Square （最終 push 2026-12-01、**一次**） |
| **`discovery-loop`**（Wes Sander / `ucsandman`） | 低コスト LLM 誘導プログラム進化（Claude Fable 5.1・約 400 行 Python・ソルバ完全置換・コード非共有チェッカー；※ "Claim Notary" は `arXiv:2609.05093v1` 本文に記載なし）[事実:`arXiv:2609.05093v1` p.1–4; 第 7 節] | $N \in \{101\text{–}114\}$ の 10 件で当時の Packomania 記録を `+2.43%`〜`+5.39%` 改善（総 LLM 費 \$27.72、全 10 件とも初回更新は `Iter 0 (seed)`）；`2026-11-17` 版では $N=106, 109$ を保持（`[14]`）[事実:`arXiv:2609.05093v1` Table 1; `outputs/audit_csqv_table.csv`] | **許容誤差ゼロ＋実行可能縮小（コード非共有チェッカー）**；ただし有理数・多倍長か浮動小数点か、接触数 `≥ 3N` 検査の有無は本文 PDF に記載なし（未確認）[事実:`arXiv:2609.05093v1` Sec. 3.4; 第 7 節] | 論文対象: $N \in \{26, 32, 101\text{–}103, 105\text{–}109, 111, 114\}$（12 点）[事実:`arXiv:2609.05093v1` Sec. 4.1] | https://arxiv.org/abs/2609.05093 （v1: 2026-09-04、**一次**・本文 PDF 精読済）、https://github.com/ucsandman/discovery-loop （最終 push 2026-11-29、**一次**） |
| **Active-Set Escape from Equioscillating and KKT Optima**（Lindell S. Cumes） | 逐次線形計画＋ニュートン研磨が停滞する KKT 停留点に対し、活性制約集合を意図的に組み替えて再最適化する「活性集合脱出（active-set escape）」[事実:alphaXiv 2026-10-30] | $C_1$ 自己相関不等式の上界更新および 306 件の円充填記録を報告 [事実:alphaXiv 2026-10-30] | **要原文確認**（PDF 原文で検証許容・厳密性を要精査）[推定] | 306 件（詳細 $N$ 範囲は PDF 原文要確認）[事実:alphaXiv 2026-10-30] | https://www.alphaxiv.org/ （2026-10-30、**一次**プレプリント；正確な arXiv/alphaXiv ID は第 5 節の原文確認対象） |
| **近縁古典手法: Birgin & Sobral (2008) / Addis et al. (2008) / Grosso et al. (2010)** | 2 階微分可能 NLP＋拡張ラグランジュ法（ALGENCAN）[事実:Birgin & Sobral 2008]；単調/集団ベースンホッピング（MBH/PBH）[事実:Addis et al. 2008; Grosso et al. 2010] | 主対象は **容器寸法最小化**（固定半径の等円・不等円を最小正方形/円に充填）；`csqv`（可変半径和最大化）とは目的関数が異なる [事実:各論文] | **数値のみ**（倍精度浮動小数点 NLP 収束）[事実:各論文] | $N \le 130$ 程度（等円・不等円容器最小化）[事実:Addis et al. 2008] | https://doi.org/10.1016/j.cor.2006.11.002 （2008、**一次**）、INFORMS J. Comput. 20(4):516–524（2008、**一次**）、J. Glob. Optim. 47(1):63–81（2010、**一次**） |

---

## 2. LLM・進化的探索による数学最適化研究（円充填・半径和の扱いと検証方法）

### AlphaEvolve が本研究と同じ種類の問題を扱ったかの一次確認
**はい、同じ問題である** [事実:arXiv:2506.13131 Appendix B.12]。Google DeepMind の技術報告 **AlphaEvolve**（Novikov et al., `arXiv:2506.13131`, 2025 年 6 月）は、付録 **Appendix B.12** において **「単位正方形内に $N$ 個の可変半径の円を重なりなく配置し、半径和 $\sum r_i$ を最大化する問題」**（すなわち Packomania `csqv` と同一の定式化）を明示的に扱い、$N = 26$（従来 `2.634` → `2.6358` 台）および $N = 32$（従来 `2.936` → `2.937` 台）の記録を更新した [事実:arXiv:2506.13131; `data/raw/csqv.html` 参照 `[4]`]。一方、**FunSearch**（Romera-Paredes et al., *Nature*, 2024）はキャップ集合問題・許容集合・オンラインビンパッキングを扱っており、**二次元幾何円充填（`csqv`）は扱っていない** [事実:Nature 625:468–475, DOI `10.1038/s41586-023-06924-6`]。

### 表 2: LLM・進化的探索による数学最適化研究と検証方法の比較

| 研究・システム（著者） | 円充填 / 半径和（`csqv`）の扱い | 対象 $N$ と代表スコア | 探索方式（LLM の役割） | 検証方法・水準 | 出典 URL・日付・一次/二次 |
|---|---|---|---|---|---|
| **FunSearch**（Romera-Paredes et al., DeepMind） | **非対象**（キャップ集合・許容集合・オンラインビンパッキング） [事実:Nature 2024] | — | 凍結 LLM による優先度関数コード生成＋島モデル進化的探索 [事実:Nature 2024] | 自動評価器（離散組合せ構造の厳密実行判定；幾何丸め誤差は生じない）[事実:Nature 2024] | https://doi.org/10.1038/s41586-023-06924-6 （オンライン 2023-12-14、刊行 2024-01、**一次**） |
| **AlphaEvolve**（Novikov et al., DeepMind） | **対象（同一問題 `csqv`）**：Appendix B.12 で正方形内可変円の半径和最大化を実施 [事実:arXiv:2506.13131] | $N = 26$ (`2.6358` 台)、$N = 32$ (`2.937` 台) [事実:arXiv:2506.13131] | 複数 LLM（Gemini 系）によるコード差分生成＋自動評価器フィードバックの進化的ループ [事実:arXiv:2506.13131] | **数値評価器ベース**（浮動小数点での非重複・境界検証）。独立再現では厳密有理数検査時に倍精度丸め境界（`~1e-17`）の微小違反が生じ得ると指摘あり [事実:arXiv:2506.13131; 独立検証報告] | https://arxiv.org/abs/2506.13131 （2025-06、**一次**） |
| **OpenEvolve（Issue #156）**（Y. Wang ほかオープンソース再現） | **対象（`csqv`）**：AlphaEvolve のオープンソース再現ベンチマーク [事実:GitHub `openevolve#156`] | $N = 26$ (`2.635977394746595`) [事実:GitHub `openevolve#156`] | LLM 進化的コード生成（最終的に多段階初期配置＋`scipy.optimize.minimize(SLSQP)` 呼出へ収束）[事実:GitHub `openevolve#156`; Pokutta 2026] | **数値のみ**（Python `evaluator.py` による倍精度検証、`validity = 1.0`）[事実:GitHub `openevolve#156`] | https://github.com/algorithmicsuperintelligence/openevolve/issues/156 （2025-07、**一次**） |
| **ShinkaEvolve**（Lange, Imajuku, Cetin, Sakana AI） | **対象（`csqv`）**：サンプル効率評価の主要ベンチマークとして使用 [事実:arXiv:2509.19349] | $N = 26$（約 150 サンプルで当時最先端級を達成）[事実:arXiv:2509.19349] | 新規性棄却サンプリング＋バンディット LLM アンサンブルによるコード進化 [事実:arXiv:2509.19349] | **数値評価器ベース**（自動 Python 評価器での非重複・境界検証）[事実:arXiv:2509.19349] | https://arxiv.org/abs/2509.19349 （2025-09-17、**一次**） |
| **ThetaEvolve**（Yiping Wang et al., UW / Microsoft） | **対象（`csqv`）**：テスト時強化学習（RL）の主要未解決問題ベンチマーク [事実:arXiv:2511.23473] | $N = 26$ (`2.63598308`；小型 OSS モデル DeepSeek-R1-0528-Qwen3-8B で達成）[事実:arXiv:2511.23473] | 単一 LLM のテスト時強化学習＋プログラムデータベースによる進化的コード探索 [事実:arXiv:2511.23473] | **数値評価器ベース**（探索時許容 `1e-6` 等のモジュール評価器＋厳格チェック切替オプション）[事実:arXiv:2511.23473] | https://arxiv.org/abs/2511.23473 （2025-11-28、**一次**） |
| **Simple Baselines are Competitive with Code Evolution**（Gideoni, Risi, Gal） | **対象（`csqv`）**：AlphaEvolve 系ベンチマーク（`pack_circ26` 等）でコード進化と単純基準法を対照比較 [事実:arXiv:2602.16805] | $N = 26$ ほか複数ベンチマーク [事実:arXiv:2602.16805] | **反証・対照研究**：複雑な LLM コード進化に対し、同一探索空間での IID ランダム探索・逐次条件付き探索（SCS）が同等以上であることを実証 [事実:arXiv:2602.16805] | **数値評価器ベース**（対象ベンチマーク標準の自動評価器を踏襲）[事実:arXiv:2602.16805] | https://arxiv.org/abs/2602.16805 （v1: 2026-02-18, v2: 2026-10-12、**一次**） |
| **Hyra（Tencent Hunyuan）**（Haowei Lin ほか） | **対象（`csqv` ほか複数幾何充填）**：自律科学発見エージェントによる記録探索 [事実:GitHub `Hyra-results`; `data/raw/csqv.html` `[8]`] | Packomania `2026-11-17` 版で $N=26: 2.635983084919$ を保持（`[8]`）[事実:`outputs/audit_csqv_table.csv`] | 自律エージェントによる最適化コード・配置探索 [事実:GitHub `Hyra-results`] | **数値のみ（Packomania 12 桁収録）**[事実:`outputs/g0_coord_audit.csv`] | https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/packing_records/records/ （2026-07、**一次**） |
| **本研究（比較位置づけ）** | **対象（`csqv`）**：大規模 $N$（$N = 501 \sim 1411$）の厳密監査＋事前登録対照実験＋単調性成立行からの記録探索 [事実:`docs/preregistration.md`] | `eval` 15 行（$N=636 \sim 1411$）で `12/15`（$p=0.018$）；単調性成立行 10 行（$N=524 \sim 1397$）で事前登録定義 `8/10`・事後分類 `7/10`（うち 3 件 `585, 1101, 1397` は 2026-12-01 公開の Hillenbrand リポジトリも超過）[事実:`outputs/g3_eval_15rows_results.json`; `outputs/exp3_genuine_record_search.json`; 第 6 節] | 人間統制下の事前登録対照実験（`dev` 8 行のみで Gemini が 8 変種を設計・1 変種凍結し、凍結基準法 `Arm0′` と `eval` 1 回限り比較）[事実:`docs/preregistration.md`] | **厳密有理数＋多倍長 2 実装一致検証**：50 桁切り捨て縮小成果物 `(a′)` を `fractions.Fraction` と `mpmath`（80 桁）で**無縮小・許容ゼロ**かつ `≥ 3N` 接触検証＋第三者（Claude 側）独立検証（17:41 版で 138 項目一致；定義修正後は再照合待ち）[事実:`docs/preregistration.md`; `outputs/commitment_2026-12_v2.txt`] | 本リポジトリ `docs/preregistration.md`（2026-12-05、**一次**） |

---

## 3. `Arm1`（`v6_mech_slp_rescue`）各部品の既知性調査と本研究の新規性評価

### 3.1 `Arm1` 各部品は既知の技法か

結論として、**`Arm1`（`v6_mech_slp_rescue`）を構成する主要部品はすべて既存の数理最適化・離散幾何・粒子充填物理学において確立された既知の技法である** [事実:下表の各一次出典]。

| `Arm1` 内の部品 | 本研究での具体的役割（[`src/arm1_variants.py`](../src/arm1_variants.py)） | 既知性の判定 | 一次出典（URL・日付・一次/二次） |
|---|---|---|---|
| **拡張ラグランジュ法（ALM）** | `relax_all_circles_sparse_alm`: 全 $N$ 円の疎近傍ペアに対する段階的ペナルティ強化＋L-BFGS-B で重複を解消し `≥ 3N` 接触を回復 | **既知（古典手法）**。1969 年に確立され、円・球充填の大規模連続最適化にも ALGENCAN 等で広く適用済み [事実:Hestenes 1969; Powell 1969; Birgin & Sobral 2008] | Hestenes (1969) *JOTA* 4:303–320 (https://doi.org/10.1007/BF00927673, 1969, **一次**); Powell (1969) *Optimization* pp.283–298 (1969, **一次**); Birgin & Sobral (2008) *Comput. Oper. Res.* 35(7):2357–2375 (https://doi.org/10.1016/j.cor.2006.11.002, 2008, **一次**); Birgin & Martínez (2014) *SIAM* (https://doi.org/10.1137/1.9781611973365, 2014, **一次**) |
| **凸凹法＋逐次線形計画（CCP-SLP）** | `ccp_slp_finish`: 非凸な非重複制約 $r_i + r_j - \|p_i - p_j\|_2 \le 0$ を現在点の単位法線方向で線形化（厳密な内部凸近似）し、信頼領域付き HiGHS LP を反復して実行可能 KKT 頂点へ収束させる | **既知（確立手法）**。DC 計画に対する CCP は Yuille & Rangarajan (2003)・Lipp & Boyd (2016) で定式化され、球・円充填の SLP（線形計画反復）も Torquato & Jiao (2010) や `circle-packing-sota` (2026) で確立済み [事実:Lipp & Boyd 2016; Torquato & Jiao 2010; GitHub `jasonzliang`] | Yuille & Rangarajan (2003) *Neural Comput.* 15(4):915–936 (https://doi.org/10.1162/08997660360581958, 2003, **一次**); Lipp & Boyd (2016) *Optim. Eng.* 17:263–287 (https://doi.org/10.1007/s11081-015-9294-x, 2016, **一次**); Torquato & Jiao (2010) *Phys. Rev. E* 82:061302 (https://doi.org/10.1103/PhysRevE.82.061302, 2010, **一次**); Liang (2026) https://github.com/jasonzliang/circle-packing-sota/ (2026, **一次**) |
| **剛性行列・KKT 乗数（自己応力）と 1/2 自由度機構の追跡** | `_fast_kkt_multipliers`, `_step_along_1dof_mechanism`, `_step_along_2dof_mechanism`: `3N` 活性接触行列の乗数 $\lambda$ を解き、負乗数（一次不安定方向）または最弱正乗数 1〜2 本を解放した連立系から 1/2 自由度機構ベクトルを算出して鞍点越えを試行 | **既知（理論基盤・KKT 活性集合脱出ともに先行例あり）**。接触剛性行列・自己応力・微小機構・プレストレス安定性は Connelly & Whiteley (1996) や Donev et al. (2004) で確立 [事実:Connelly & Whiteley 1996; Donev et al. 2004]。さらに `csqv` の KKT 停滞点から活性制約を組み替えて脱出する発想自体も Cumes (2026-10-30, active-set escape) や Liang (2026, SLP-KKT) に先行例がある [事実:alphaXiv 2026-10-30; GitHub `jasonzliang`] | Connelly & Whiteley (1996) *SIAM J. Discrete Math.* 9(3):453–491 (https://doi.org/10.1137/S0895480192229236, 1996, **一次**); Donev, Torquato, Stillinger & Connelly (2004) *J. Comput. Phys.* 197(1):139–166 (https://doi.org/10.1016/j.jcp.2003.11.022, 2004, **一次**); Cumes (2026-10-30, alphaXiv, **一次**) |
| **空隙検出・円の分裂（mitosis）・小円除去＋再挿入（apoptosis）** | `enumerate_apollonian_voids`, `_split_one_circle_into_two`, `_select_local_apop_mito_pair`: 接触グラフ・アポロニウス空隙の列挙、大円 1 個の 2 分裂、近傍小円除去と大円分裂の対によるトポロジ組替え | **既知の探索操作族**。多分散円充填の精密空隙検出と配置ジャンプは Specht (2015)、ベースンホッピングと局所・大域摂動によるトポロジ遷移は Addis et al. (2008)・Grosso et al. (2010)、成長圧縮系は Lubachevsky & Stillinger (1990) に先行例がある [事実:Specht 2015; Addis et al. 2008; Grosso et al. 2010; Lubachevsky & Stillinger 1990] | Specht (2015) *Proc. R. Soc. A* 471:20150421 (https://doi.org/10.1098/rspa.2015.0421, 2015, **一次**); Lubachevsky & Stillinger (1990) *J. Stat. Phys.* 60:561–583 (https://doi.org/10.1007/BF01025983, 1990, **一次**); Addis et al. (2008, **一次**); Grosso et al. (2010, **一次**) |

### 3.2 本研究の新規性の正直な 3 軸評価（手法・手続き・結果）

| 評価軸 | 正直な新規性水準 | 根拠と限界 |
|---|---|---|
| **1. 手法（Algorithmic Novelty）** | **低い（既知技法の組合せ）** [意見] | ALM・CCP-SLP・剛性/KKT 乗数・活性集合脱出・空隙検出・円分裂/除去はいずれも既知技法であり、さらに `csqv` における厳密有理数検証・SLP-KKT・活性集合脱出は Liang (2026)、Castro (2026)、Hillenbrand (2026)、Cumes (2026) にも先行例がある [事実:第 1・3.1 節]。加えて G3 事後アブレーション（`eval` 15 行）では、`Arm1` が `Arm0′` を上回った平均利得の **81.2%（`11/15` 行で `≥ 0.05`）が CCP-SLP 救済（頑健化）単独で説明**され、脱出寄与は **18.8%（`7/15` 行）**にとどまった [事実:`outputs/exp1_eval_ablation_arm0p_slp.json`]。単調性成立行 10 行の記録探索では事前登録定義で `4/10` 対 `8/10`、事後分類（`> init50d + 1e-9`、閾値も事後選択）で `0/10` 対 `7/10` となったため [事実:`outputs/exp3_genuine_record_search.json`]、この差が確認実験 G4 で `B1`（`Arm0′+SLP`）に対して再現するかを確認する意義はある [意見]。 |
| **2. 手続き（Procedural / Methodological Novelty）** | **中〜高（本研究の核心）** [意見] | `Gideoni et al. (2026)` や `Berthold et al. (2026)` が示したとおり、LLM 支援発見では基準法設計と評価の厳密性が不可欠であり、Sander (`arXiv:2609.05093`) や Liang・Hillenbrand もゼロ許容の独立検証を採用している [事実:arXiv:2602.16805; arXiv:2601.05943; arXiv:2609.05093; GitHub 各リポジトリ]。本研究の独自性は、(a) **事前登録コミット＋`dev`/`eval` 厳格分離＋コード凍結＋1 回限りホールドアウト符号検定**、(b) **検証前ハッシュ連鎖台帳による自己申告監査**、(c) **50 桁縮小成果物 `(a′)` の無縮小・許容ゼロ独立 2 実装検証＋別主体（Claude 側）独立検証**（17:41 版で 138 項目一致；定義修正後は再照合待ち）、(d) **LLM および人間監督過程で実際に起きた誤りの隠蔽なき分類**を一体で実証した点にある [事実:`docs/preregistration.md`]。（誤りの記録は第 3.3 節に集約。） |
| **3. 結果（Empirical / Artifact Novelty）** | **限定的・条件付き（優先権非主張）** [意見] | (a) Packomania `csqv`（ページ更新日 `2026-11-17`、取得日 `2026-12-04`、全 5,112 行）の再現可能な厳密監査（連続非単調 127 行・G3 対象 23 行、HTML 和と 12 桁ファイル厳密和の不一致 4,599 行・最大 `8.7e-11`、12 桁最近接丸め理論上限 `(√2+1)×1e-12` と厳密縮小合格率 `0.137%`）[事実:`outputs/g0_summary.json`]、(b) 事前登録 `eval` 15 行での `12/15`（$p = 0.0176$、下限ちょうど；別シード `10〜12/15`）[事実:`outputs/g3_eval_15rows_results.json`; `outputs/exp2_eval_multiseed_results.json`]、(c) 単調性成立行 10 行の記録探索で、事前登録定義 `8/10` のうち事後分類で実質的更新とした 7 件（`524, 585, 746, 852, 1101, 1126, 1397`）が Packomania `2026-11-17` 版を上回った [事実:`outputs/exp3_genuine_record_search.json`]。ただし第 6 節の公開 GitHub 新規性照合の結果、**うち 4 件（`524, 746, 852, 1126`）は 2026-12-01 公開の `Audrey-makes/Circles-in-a-Square` が既に上回っており**、確認済み公開リポジトリ群を上回るのは **3 件（`585, 1101, 1397`）のみ**である [事実:第 6 節]。さらに Packomania の保留キュー（Wilfred Heap `501–10000` 9,350 件等）が存在するため、残り 3 件についても世界的優先権は主張しない [事実:`data/raw/pending-requests.html`]。 |

### 3.3 誤りの記録（論文用：LLM および監督過程で検出・修正された誤り全 8 件）

本研究の主題（「事前登録と独立検証でどこまで信頼できるか」）の実証データとして、数値検証では不一致 0 件であった一方で、文章・実装・手順・出典確認・監督過程で発生し検出された誤り全 8 件を以下に記録する（内訳：Gemini 側 6 件、Gemini と監督側の両方 1 件、監督側 1 件）[事実:`docs/preregistration.md`; 独立検証履歴]：

1. **Gemini（文章）**: 12 桁丸めについて「一般的崩壊の実験的証明」と言い過ぎた（指摘により「最近接丸めでは 3/3 不合格、12 桁格子上の両立可能性は未検証」へ撤回済み）[事実:`docs/preregistration.md` 第 2 節]。
2. **Gemini（実装）**: 基準法 `Arm0′` の欠陥を `dev` の `N=1014` で 2 回修正した（(i) 中心固定 LP のみでは 50 桁研磨が全件失敗したため局所 SLSQP を追加、(ii) 局所パッチ外側固定で境界接触が剥がれ全件破棄される不具合を KKT 診断で検出し全 $N$ 疎 ALM＋半径 LP 回復を追加）[事実:`docs/preregistration.md` 第 3 節]。
3. **Gemini（文章）**: 対象行の名前の逆転（単調性成立行 10 行 $S(N) > S(N-1)$ の表題を「非単調性違反行」と誤記し、「単調性成立行」へ全 5 箇所を修正）[事実:commit `0516f33`]。
4. **Gemini（文章）**: 無作為の比較なしに「段階 C の狙い撃ちが極めて有効」と断定した（指摘により「$R(N)$ の下側から選んだ 90 行で 13 行が当たった（無作為な行との比較はまだない）」へ撤回し、第 2 ラウンドの事前登録対照実験では狙い撃ち `0/45` 対 無作為 `2/45`、両側 $p = 0.4944$ で外れた）[事実:`outputs/g5_screen_60s_results.json`; `outputs/g5_round2_comparison.json`]。
5. **Gemini（手順）**: テストが落ちても止まらなかった（5 回の内訳は既出）。また、停止の分岐で「完了」の印を付けた [事実:実験ログ・監督記録]。
6. **Gemini と監督側（出典）**: 補題から導いた上界 $\sqrt{N/(2\sqrt{3})}$ を Agarwal 論文（`arXiv:2610.13962`）の記載として扱った。監督側も原論文を確かめずに「既知」と書いた（原論文に一般の $N$ の記載はなく、「Agarwal の補題から導出（論文に一般の $N$ の記述はない）」へ訂正済み）[事実:arXiv:2610.13962; `outputs/stage_c_rn_analysis.json`]。
7. **監督側（助言した Claude と、それを渡した人間）**: 事前登録第 9 節の定義（`S_shrunk > S_record`）では正しかった成功数 8（再研磨変動のみの `N=671` を含む）を「誤り」と判断し、定義を結果の後に書き換えさせた（`commit 928aa4c`）。独立検証がこれを見つけ、定義 `arm*_success` を元（`4/10`・`8/10`）に戻したうえで、事後の分類 `arm*_substantive_posthoc`（`0/10`・`7/10`、閾値 `1e-9` も事後選択）を別の項目にした [事実:`docs/preregistration.md` 第 9 節; `outputs/exp3_genuine_record_search.json`]。
8. **Gemini（実装・図）**: 説明用アニメーションの途中の 1 段階に、円どうしが 4.5×10⁻³ 重なった配置を選んでいた。表示していた合計は描いた円から計算した値だったが、ルールを満たさない配置の値だった。公開前に、独立検証（Claude Code）が見つけた。直したあとの図は、重なりの検査を通った途中経過だけを使うため、説明用の例の乱数の種が規則に従って 20261205 から 42 に変わった（最後の配置の和 2.099310 は同じ）。

*(注: 旧版で挙げていた「`N=671` の計上」は事前登録の原定義に沿った正しい計上であり誤りではなかったため削除し、上記 #7 の説明に含めた。)*

---

## 4. フェーズ P（G4 事前登録案）に向けた `B2` 基準法候補の整理（参考メモ；P は 12/12 後まで未着手）

フェーズ L の調査から、大規模 $N$（$N = 500 \sim 1500$）の単調性成立行（各 60 秒・無料 CPU 環境）に現実的に実装可能な先行研究基準法（`B2`）の候補は以下の 2 系統に絞られる [意見]：

1. **候補 1: 逐次線形計画（SLP）反復＋ランダム摂動ベースンホッピング**（Torquato & Jiao 2010 `Phys. Rev. E 82:061302` の LP ベース充填＋Addis et al. 2008 / Grosso et al. 2010 の単調ベースンホッピング、および `jasonzliang/circle-packing-sota` 2026 の SLP＋ベースンホッピング構成に対応）[事実:各一次出典]。既存の HiGHS 疎 LP 基盤上で外部商用ソルバなしに実装可能 [推定]。
2. **候補 2: 汎用オープンソース大域/局所 NLP ソルバの直結**（Berthold et al. 2026 `arXiv:2601.05943` の SCIP あるいは `OpenEvolve #156` の多段階 `SLSQP`）。ただし SCIP の空間分枝限定法は $N \ge 500$（変数 $3N \ge 1500$、二次制約 $\sim O(N^2)$）では 60 秒予算内に局所解すら厳密処理しにくい恐れがある [推定]。

*(注: 実際の `B2` 選定および G4 事前登録案 `docs/preregistration_g4_draft.md` の作成は、ご指示どおり 12/12 の Gemini Challenge 提出完了後まで着手しない。)*

---

## 5. PDF 原文で直接確かめるべき箇所の一覧（フェーズ W 論文執筆前チェックリスト）

本調査の arXiv・査読論文項目は、公開メタデータ・抄録・Web 一次ページの参照に基づく部分を含む。フェーズ W（論文執筆）までに、以下の PDF 原文箇所を直接ダウンロード・精読して引用数値と検証水準を確定する必要がある [意見]：

| 対象文献（URL） | PDF 原文で直接確認すべき具体箇所 |
|---|---|
| **AlphaEvolve** (`https://arxiv.org/abs/2506.13131`) | (1) Appendix B.12 の $N=26, 32$ の正確な有効桁数（`2.6358...`, `2.937...`）と算出元、(2) 評価器の浮動小数点許容値・厳密検証の有無、(3) arXiv v1 の正確な提出日。 |
| **ThetaEvolve** (`https://arxiv.org/abs/2511.23473`) | (1) 表中の $N=26$ (`2.63598308`) および $N=32$ の厳密スコア・試行回数・計算予算、(2) 評価器（`1e-6` 許容 vs 厳格モード）のどちらで本文スコアを算出しているか。 |
| **ShinkaEvolve** (`https://arxiv.org/abs/2509.19349`) | (1) $N=26$ の正確な到達スコアと評価予算（150 サンプルの定義）、(2) 評価器の許容値・厳密検証の有無。 |
| **Gideoni, Risi & Gal** (`https://arxiv.org/abs/2602.16805`) | (1) `pack_circ26` における IID RS / SCS とコード進化の正確な数値表・統計検定方法、(2) 探索空間固定の定義（本研究の `Arm0′` 設計との対応関係）。 |
| **Berthold, Kamp, Mexi, Pokutta & Pólik** (`https://arxiv.org/abs/2601.05943` および `https://arxiv.org/abs/2605.04850`) | (1) `csqv` で扱った正確な $N$ の一覧と SCIP / FICO Xpress の各到達スコア・計算時間、(2) ソルバ出力に対する厳密有理数検証・縮小証明を実施しているか、浮動小数点許容（例: `1e-6`〜`1e-9`）のみか。 |
| **Wes Sander (`discovery-loop`)** (`https://arxiv.org/abs/2609.05093`) | **本文 PDF 精読済み（2026-12-08、第 7 節・表 5 参照）**。本文に未記載だった算術型（有理数／浮動小数点）・縮小幅・接触数判定・"Claim Notary" の実装有無は、必要に応じ GitHub コード側で確認要。 |
| **Lindell S. Cumes** (`alphaXiv`, 2026-10-30, *Active-Set Escape*) | (1) 正確な永続 URL / ID・査読状態、(2) 306 件の円充填記録の $N$ 範囲・検証水準（厳密か数値か）、(3) 活性集合脱出アルゴリズムと本研究 `Arm1` の最弱 KKT 乗数機構追跡との技術的異同。 |
| **Specht (2015)** (`https://doi.org/10.1098/rspa.2015.0421`) | (1) 多分散円充填の空隙検出・配置ジャンプ手法の計算量と `csqv`（可変半径和最大化）への直接適用範囲、(2) Packomania 内部での接触判定・12 桁出力仕様の記述有無。 |
| **Birgin & Sobral (2008)** (`https://doi.org/10.1016/j.cor.2006.11.002`) / **Torquato & Jiao (2010)** (`https://doi.org/10.1103/PhysRevE.82.061302`) | (1) 規模 $N$ と 1 反復計算量（ALM / SLP）の理論・実測スケーリング、(2) 本研究の G4 `B2` 基準法設計で参照すべき具体的な信頼領域・ペナルティ更新則。 |
| **Connelly & Whiteley (1996)** (`https://doi.org/10.1137/S0895480192229236`) / **Donev et al. (2004)** (`https://doi.org/10.1016/j.jcp.2003.11.022`) | (1) 剛性行列・自己応力・プレストレス安定性の厳密定義（可変半径系への拡張時の自由度 $3N$ と等半径系 $2N$ の違いの正確な引用）。 |
| **Agarwal (2026)** (`https://arxiv.org/abs/2610.13962`) / **Fejes Tóth (1950)** | (1) 上界 $\sqrt{N/(2\sqrt{3})}$ は Agarwal の補題から導出したものであり論文に一般の $N$ の記述はない（一般の $N$ は面積上界のみ）ことの再確認、(2) 古典文献 Fejes Tóth (1950) に半径和／周長和の漸近上界がどの形で書かれているかの原文確認。 |

---

## 6. 公開 GitHub リポジトリおよび保留キューに対する 7 件の新規性確認（2026-12-05 時点・読取専用調査）

Packomania `csqv.html` に参照されている主要公開 GitHub リポジトリ 7 件（外部への連絡・座標保存は一切なし、API・公開サマリーファイルのみ読取照会）および取得済み `data/raw/pending-requests.html` に対し、事後分類 7 件（`N = 524, 585, 746, 852, 1101, 1126, 1397`）の重複と大小関係を確認した [事実:2026-12-05 GitHub API / raw 照会]。

### 表 3: 公開 GitHub リポジトリの $N$ 範囲と 7 件との重複確認

| リポジトリ（作者・最終更新 UTC） | 扱っている $N$ の範囲と公開結果 | 私たちの 7 件との重複 | 重複行での大小関係（相手 vs 私たちの `S_shrunk`） |
|---|---|---|---|
| **`Audrey-makes/Circles-in-a-Square`**（Audrey Hillenbrand、`2026-12-01`） | **`N = 111〜10002`（5,029 件）**。全 5,029 件を厳密実行可能性・有理数和で検証 PASS（`VERIFICATION_SUMMARY.json`）、うち 4,894 件が外部基準を `> 1e-6` 上回る [事実:GitHub `README.md`, `VERIFICATION_SUMMARY.json`] | **全 7 件が重複**（`524, 585, 746, 852, 1101, 1126, 1397`） | **4 件（`524, 746, 852, 1126`）は相手が上回る**；**3 件（`585, 1101, 1397`）は私たちが上回る**（詳細: 表 4）[事実:GitHub `data/RESULTS.csv`] |
| **`jasonzliang/circle-packing-sota`**（Jason Liang、`2026-11-28`） | `N = 1〜500`（連続）および `N = 501〜10000` の疎な 84 点（計 583 点、厳密有理数・ゼロ許容検証；Packomania `2026-10-05` 基準で 472 勝）[事実:GitHub `sota/README.md`] | **0 件**（`N > 500` は疎な 84 点のみで 7 件は非含有） | — |
| **`arnoldcastro5000/csqv-circle-packing`**（Arnold Castro、`2026-09-24`） | `N ∈ {84, 93–99, 118–121, 141–143}`（計 15 点、ゼロ許容検証）[事実:GitHub tree] | **0 件** | — |
| **`ucsandman/discovery-loop`**（Wes Sander、`2026-11-29`） | `csqv` 公開配置は `N ∈ {26, 32, 101–103, 105–109, 111, 114}`（ゼロ許容検証；`arXiv:2609.05093`）[事実:GitHub tree] | **0 件** | — |
| **`RasimAbiyev/circle-packing-explorations`**（Rasim Abiyev、`2026-08-16`） | `N ∈ {26, 50, 104, 110, 120, 125, 130, 135, 140, 150, 155, 160, 170}`（計 13 点）[事実:GitHub tree] | **0 件** | — |
| **`Tencent-Hunyuan/Hyra-results`**（Haowei Lin ほか、`2026-12-04`） | `AI4Science/packing_records/records/` の `cirRsqu` は `N ∈ {26, 33–40}`（9 点）[事実:GitHub contents API] | **0 件** | — |
| **`jviquerat/pbo`**（Jonathan Viquerat、`2025-07-29`） | 主にベンチマーク関数および小規模 $N \le 10$ の `spheres_in_squares` [事実:GitHub tree] | **0 件** | — |

### 表 4: `Audrey-makes/Circles-in-a-Square`（2026-12-01 公開版）との 7 行直接比較

| $N$ | Packomania `2026-11-17` 版 `S_record` | 私たちの `S_shrunk`（先頭 15 桁） | Hillenbrand `2026-12-01` 公開値（`data/RESULTS.csv` 厳密和→15 桁） | 差（Hillenbrand − 私たち） | 相手が上回るか |
|---:|---:|---:|---:|---:|:---:|
| **524** | `12.187372337766` | `12.187802102234164` | `12.188728305956565` | `+0.000926203722` | **はい（相手が上）** |
| **585** | `12.886429255246` | `12.887864922389627` | `12.887340610919081` | `-0.000524311471` | **いいえ（私たちが上）** |
| **746** | `14.548131444825` | `14.550852727964926` | `14.558378716555229` | `+0.007525988590` | **はい（相手が上）** |
| **852** | `15.572325053383` | `15.572397996021710` | `15.572399563751674` | `+0.000001567730` | **はい（相手が上）** |
| **1101** | `17.705474902552` | `17.710247182564702` | `17.710120046148622` | `-0.000127136416` | **いいえ（私たちが上）** |
| **1126** | `17.922263331865` | `17.922359312918782` | `17.922875662384757` | `+0.000516349466` | **はい（相手が上）** |
| **1397** | `19.976474012302` | `19.976850595962373` | `19.976595168774227` | `-0.000255427188` | **いいえ（私たちが上）** |

- **保留キュー（未公開提出）の状況** [事実:`data/raw/pending-requests.html`, `2026-12-02` 表示]: `Audrey Hillenbrand`（`01-Dec-2026`、5,029 件、上記 GitHub 公開版に対応）の他に、**Wilfred Heap**（`23-Nov-2026`、`501–10000` に 9,350 件）、**Ajet & Rajan Alimi**（`29-Nov-2026`、`501–1479` に 129 件）、**Willy Nilsson**（`30-Nov-2026`、`636–5420` に 92 件）の未処理・非公開提出が 7 件の範囲と重なっている。したがって、GitHub 公開リポジトリ群を上回った 3 件（`N = 585, 1101, 1397`）についても、世界的優先権は主張できない [意見]。

---

## 7. 直接の先行研究 Sander（`arXiv:2609.05093v1`）本文 PDF 精読に基づく比較（2026-12-08 追記）

- **精読対象（一次情報）**: Wes Sander, *"LLM-Guided Program Evolution for Circle Packing: Breaking 10 Packomania Records for \$28"*, `arXiv:2609.05093v1`（2026-09-04 公開、全 8 ページ、URL: https://arxiv.org/abs/2609.05093 / PDF: https://arxiv.org/pdf/2609.05093v1）[事実:`arXiv:2609.05093v1` 本文 PDF 全 8 ページを 2026-12-08 に精読]。
- **記述原則**: 表 5 の Sander 側記述は **同 PDF 本文で直接確認した事項のみ** を記載し、本文に記述がなく確認できなかった事項は明示的に **「未確認」** と記した。

### 表 5: Sander（`arXiv:2609.05093v1`、本文 PDF 確認）と本研究の比較

| 扱った $N$ の範囲 | 手法（LLM がどう関わったか） | 検証の方法（厳密か、許容誤差はいくつか） | Packomania に提出したか、採用されたか | 私たちとの違い |
|---|---|---|---|---|
| **全 12 ターゲット**: $N \in \{26, 32, 101, 102, 103, 105, 106, 107, 108, 109, 111, 114\}$（Sec. 4.1, p.4）。うち $N = 101\text{–}114$ の **10 件** で当時の記録を `+2.43%`〜`+5.39%`（10 件合計 `51.814380 → 54.406044`, `+5.00%`）改善（Table 1, p.5）。$N = 26, 32$ は既知記録と一致または `10^-6` 以内に留まり未更新（Sec. 4.2, p.5）。なお $N = 104, 110, 112, 113$ は対象外（除外理由は本文**未確認**）。[事実:`arXiv:2609.05093v1` p.4–5] | **単一 LLM によるプログラム完全置換ループ（`Discovery Loop`、約 400 行 Python）**: 1 反復につき 1 回 LLM（**Claude Fable 5.1**, Claude CLI 経由）へ現最良ソルバ全文・スコアボード・直近 12 アイデア履歴・仕様を渡し、完全置換ソルバを生成（Sec. 1, 3.1–3.2, 4.1）。出発点は単純なシード（多始点ペナルティ L-BFGS-B＋LP 最適半径、`seed_solver.py`）。消費者 PC（i7-13700KF, 32 GB RAM, 6 並列, 120 秒/ターゲット, 約 8 時間）で予算上限 \$30・**15 反復（Iter 0〜14、総 LLM 費 \$27.72）** 実行（Sec. 4.1, 4.3, Table 2）。全 10 件の初回記録更新は **`Iter 0 (seed)`** で達成（Table 1）；その後の LLM 14 反復で 12 ターゲット合計スコアを `59.39 → 59.96`（Iter 1–5, \$4.96）→ `59.98`（Iter 12, 累計 \$27.72）へ伸長（Table 2, Sec. 4.4）。LLM の主な提案は接触グラフ SLSQP 研磨付きベースンホッピング、六方格子初期化＋交叉、島モデル並列、KKT-Newton 研磨、欠陥移動（Sec. 4.5）。※ 事前登録・`dev`/`eval` 分割・統計検定・同予算の強化非 LLM 基準法との対照比較は本文記載なし（**未確認**）。[事実:`arXiv:2609.05093v1` p.1–7] | **ソルバとコード非共有の独立チェッカー**（`problems/circle_packing/problem.py`）で全候補を検証（Sec. 3.1, 3.4, p.3–4）：(1) 全円の $[0, 1]^2$ 内収容を **許容誤差ゼロ（zero tolerance）** で確認、(2) 全ペアの非重複を **許容誤差ゼロ（zero tolerance）** で確認、(3) 半径和を独立再計算、(4) 数値精度誤差を除去する **厳格な実行可能縮小（strict feasibility shrink）** を適用。<br>**本文で未確認の点**: 検証器の算術型（有理数 `Fraction` や多倍長 `mpmath` か、倍精度浮動小数点か）、縮小幅の定義、接触数（`≥ 3N` 等）の検査有無、複数独立実装間の突合有無、提出ファイルの小数桁数、第三者（別主体）による再検証の有無、事前登録やハッシュ連鎖台帳（"Claim Notary" 等）の有無はいずれも本文 PDF に記載なし（**未確認**）。[事実:`arXiv:2609.05093v1` Sec. 3.4 & 全文走査] | **提出済み・採用（受理）済み**: $N = 101\text{–}114$ の **10 件** を Packomania へ提出し、Eckard Specht 氏に独立に受理されたと明記（Abstract, Sec. 1, 1.1, Table 1, Acknowledgments, p.1–2, 5, 8）。<br>**本文で未確認の点**: 提出日時・受理日時、提出ファイルの桁数・形式、$N = 26, 32$ の提出有無は本文に記載なし（**未確認**）。[事実:`arXiv:2609.05093v1` p.1–2, 5, 8] | **① $N$ の規模と競争水準**: Sander は $N \le 114$（全 10 件が `Iter 0` の単純シードで既に当時の記録を超過）であるのに対し、本研究は 1 桁大きい **$N = 501\text{–}1500$**（全 5,112 行監査、投稿 26 件は $N = 567\text{–}1397$）を対象とし、Packomania `2026-11-17` 版だけでなく `2026-12-01` 公開の Hillenbrand 版（5,029 件）も両方上回る候補に限定 [事実:`outputs/g5_submission_hp_30d_check.json`]。<br>**② 実験統制と反証**: 本研究は事前登録コミット・`dev`（8 行）/`eval`（15 行）分離・凍結コード 1 回限り対照比較（`12/15`, $p=0.0176$、勝因 81.2% が安定化・18.8% が脱出）に加え、事後の狙い撃ち仮説を事前登録の無作為対照実験で棄却（`0/45` 対 `2/45`, $p=0.4944$）し、誤り全 8 件を公開 [事実:`docs/preregistration.md`; `outputs/g5_round2_comparison.json`; 第 3.3 節]。<br>**③ 検証の厳密性と独立主体**: 本研究は 50 桁 `(a′)`・30 桁 `.pck` を有理数 `Fraction` と 80 桁 `mpmath` の **2 実装一致・無縮小・許容ゼロ・`≥ 3N` 接触** で検証し、検証前ハッシュ連鎖台帳＋**別 AI（Claude 側）の仕様ベース独立検証**（135 ファイル不一致 0 件・投稿 26 行全件検証済）を実施 [事実:`outputs/g5_indep_verify_manifest.json`]。<br>**④ 採用状況と費用**: Sander は有料 API（\$27.72）で 10 件が **受理済み**。本研究は無料枠・手元 CPU のみで 26 件を `2026-12-05` に **投稿済み・審査待ち**（保留キューが存在するため新記録とは断定しない）[事実:`logs/experiment_runs.jsonl`]。 |

#### 補足: 本文 PDF 精読で新たに判明した重要点（論文執筆時の引用上の注意）
- **初回記録更新はすべて `Iter 0 (seed)`** [事実:`arXiv:2609.05093v1` Table 1, p.5]: Table 1 の `First Improved` 列は 10 件すべて `Iter 0 (seed)` であり、当時の $N = 101\text{–}114$ の記録は LLM 呼び出し前の単純な多始点 L-BFGS-B＋LP シードだけで既に上回られていた。LLM 14 反復の寄与は 12 ターゲット合計の追加改善 `+0.59`（`59.39 → 59.98`、特に Iter 1–5 の `+0.57`）にある（Table 2, Sec. 4.4）。
- **検証の「厳密性」は本文だけでは有理数検証と断定できない** [事実:`arXiv:2609.05093v1` Sec. 3.4 & 全文検索]: 本文 PDF には `rational` / `fraction` / `mpmath` / `float` / `3N` / `notary` の語がいずれも出現せず（0 件）、ゼロ許容判定と縮小の具体的な数値型・精度は本文からは **未確認** である。
- **表 1 の 2026-11-17 時点保持状況との接続** [事実:`outputs/audit_csqv_table.csv`]: 本研究の G0 監査（Packomania `2026-11-17` 版）では Sander（`[14]`）は $N = 106, 109$ の 2 行を保持していた（論文公開 `2026-09-04` 時点の受理 10 件のうち 8 件は、その後の他者投稿によりさらに更新されたと整合する [推定]）。

