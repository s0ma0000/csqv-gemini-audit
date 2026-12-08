# 外部データの取得方法と SHA-256 一覧

本リポジトリには第三者が作成した座標データ・公開表原本（`data/` 以下）を再掲していません。
完全な再現（G0 監査・探索スクリプト・$R(N)$ 再解析）を行う場合は、以下の一次配布元から各自で外部データを取得し、指定パスへ配置してください。
（なお、`pytest` および図 ①〜④ の再生成は外部データなしで実行可能です。）

## 1. 外部データ一覧と照合用 SHA-256

| 配置パス（リポジトリ相対） | 配布元・取得先 URL | サイズ (bytes) | 取得時の SHA-256 | 備考 |
|---|---|---:|---|---|
| `data/raw/csqv.html` | https://www.packomania.com/csqv/csqv.html | 1,282,851 | `452231d52457b71c92947b895afe4bf0a130ea1ecc65fa483e6d42fe0779d783` | Packomania `csqv` 記録表（ページ更新 `2026-11-17`、取得 `2026-12-04` UTC） |
| `data/raw/sumradii.txt` | https://www.packomania.com/csqv/sumradii.txt | 105,914 | `7630074df7b42e0e1790e3ebc5a5263c19f706b9830d351639a1bd1ecec1a975` | Packomania 半径和一覧テキスト |
| `data/raw/csqv_coords.tar.gz` | https://www.packomania.com/csqv/csqv_coords.tar.gz | 283,261,291 | `0686000866646ada59318525fd2335020043493d7337e86f61010c9e516f6154` | Packomania 12 桁座標アーカイブ（全 5,112 配置） |
| `data/raw/hints.html` | https://www.packomania.com/hints.html | 5,030 | `3c7eb576ce43c98341c0d731c396ddb77cfab6f128da9e8cc7cd9e34ac80fd9d` | Packomania 投稿規定・形式仕様 |
| `data/raw/pending-requests.html` | https://www.packomania.com/pending-requests.html | 16,164 | `3eed91b95cf35edc474715600bdd2d949e5c9d42ada5715b31ef0b1e321375af` | 審査待ち一覧（`2026-12-02` 表示版） |
| `data/raw/packo_root.html` | https://www.packomania.com/ | 19,668 | `d69db658e73df7bb60bc1fd27797fd482140be3565113ac3d002e99f3b7fec81` | Packomania トップページ |
| `data/interim/hillenbrand_results_2026-12-01.csv` | https://raw.githubusercontent.com/Audrey-makes/Circles-in-a-Square/81b80a11fa14f7d79f42d6b933c5b018fcfdec1b/data/RESULTS.csv | 2,293,727 | `f798f88131fb7fe586d485c64cfd63a9e822b4939cdf4fc7581e3466b95a09f5` | Audrey Hillenbrand 氏 `2026-12-01` 公開集計表（5,029 行、commit `81b80a11fa14f7d79f42d6b933c5b018fcfdec1b` 固定） |

## 2. 取得コマンド例

```bash
mkdir -p data/raw data/interim

# 1) Packomania 一次データ（Eckard Specht 氏管理；最新更新時は SHA-256 が変動します）
curl -fsSL https://www.packomania.com/csqv/csqv.html -o data/raw/csqv.html
curl -fsSL https://www.packomania.com/csqv/sumradii.txt -o data/raw/sumradii.txt
curl -fsSL https://www.packomania.com/csqv/csqv_coords.tar.gz -o data/raw/csqv_coords.tar.gz
curl -fsSL https://www.packomania.com/hints.html -o data/raw/hints.html
curl -fsSL https://www.packomania.com/pending-requests.html -o data/raw/pending-requests.html
curl -fsSL https://www.packomania.com/ -o data/raw/packo_root.html

# 2) Audrey Hillenbrand 氏 2026-12-01 公開版集計 CSV（コミット固定のため同一 SHA-256 で再現可能）
curl -fsSL https://raw.githubusercontent.com/Audrey-makes/Circles-in-a-Square/81b80a11fa14f7d79f42d6b933c5b018fcfdec1b/data/RESULTS.csv \
  -o data/interim/hillenbrand_results_2026-12-01.csv
```

## 3. 取得後のハッシュ照合例

```bash
shasum -a 256 data/raw/csqv.html data/raw/csqv_coords.tar.gz data/interim/hillenbrand_results_2026-12-01.csv
```

- **注意**: Packomania 本体のファイルは管理者による記録表更新後に内容が変わるため、完全一致の再現には `2026-11-17` 版スナップショット（上記 SHA-256）が必要です。
- 第三者データの利用・引用にあたっては、各一次配布元の利用条件および帰属表記に従ってください。
