# 別のPCで走行試験を再開する

2026年12月1日（日本時間）時点で、AWS上の実モデルでは広角・望遠の12秒生成を4条件で完了しました。連続WSMと、同じシーンの入力を10秒で巻き戻す対照まで比較済みです。最初の問いである「1時間の連続走行で車の位置・個体・動きが保たれるか」は未検証です。1時間を全数検証したのはCPUモックです。

**再開には別PCのGitHubログインだけで足ります。** 書き込み権限のあるアカウントでReleasesの **「2026-12-01 走行試験の引き継ぎ」** を開くと、本文に4条件の数値と費用、添付に元映像・WSM・CSV・HTMLがあります。旧PCのチャット、ローカルパス、AWSセッションは復元に使いません。[試験記録と成果物を開く（Releases）](https://github.com/frtkng/cosmos-mock/releases)

## 別PCのCodexに最初に貼る文

> https://github.com/frtkng/cosmos-mock の走行試験を引き継いでください。未取得ならこのPCにクローンし、main の HANDOFF.md を読んでください。GitHubのドラフトから保存済みの比較レポートと映像を復元し、まず望遠2.1～2.9秒と広角8.2～8.4秒のずれをWSMと照合してください。今回は保存済みデータを使い、AWSの累計予算5,000円を引き継いでください。

## ここまでの経緯

| 試験 | どこまで分かったか |
|---|---|
| CPUモック | 60分・108,000フレームで映像時刻の欠落は0件。望遠の位置ずれを入れた24秒の対照では、異常を入れた12～16秒を検出した。 |
| 最初のAWS試験 | NVIDIA Cosmos3-Nano-Sim-Autoの実モデルをSageMakerで起動した。入力はNVIDIA **Transfer-Auto** 配布の昼間道路WSMと冒頭実写。素材が10秒のため、12秒生成の途中で入力が先頭に戻った。 |
| 昼間道路の対照 | 同じ入力を末尾で固定して再生成。巻き戻しでは望遠で境界前の先行車と巻き戻し後のWSMに対応する車が別々に映り、末尾固定では同じ枠を追えた。 |
| 連続走行の再試験 | NVIDIA **OmniDreams** の住宅街の記録から13秒のWSMを描画し、連続入力と10秒巻き戻しの2本を生成。住宅街の2本ではシード・初期画像・プロンプト・元WSMの画素が同一。連続入力では10秒境界の持続的な二重像は再現せず、別の時刻には位置ずれが残った。 |

住宅街の初期画像はNVIDIA FirstFrameGenの生成画像です。昼間道路からは道も初期画像も変わるため、巻き戻しの影響を判断する際は住宅街同士を比較します。4条件の測定値・基準・再生成コマンドをREADMEに、遮蔽や検出漏れを含む時刻別の記録をドラフトに収録しました。[READMEの4条件比較](README.md#連続走行の12秒を再現する) ／ [昼間道路の試験](README.md#10-秒境界で車両が増えて見える現象を再現する) ／ [試験時のコード](https://github.com/frtkng/cosmos-mock/tree/7f93704cc9d6efcddefb16a722e3f9d5d0cdb825)

## 映像とレポートを復元する

ブラウザではドラフトの **Assets** から `Cosmos-Sim-Auto-Continuous-12s.zip` を保存し、展開先の `index.html` を開きます。「望遠」から「11秒」を選ぶと、左列にWSM、右列に生成映像が4条件同時に出ます。望遠2.1～2.9秒と広角8.2～8.4秒の拡大画像は、その下の「連続入力でも残った例」にあります。ドラフトが一覧に出ない場合は書き込み権限のあるアカウントでGitHubにサインインしてください。[試験記録と添付ファイル](https://github.com/frtkng/cosmos-mock/releases)

GitHub CLIで復元する場合は、クローンしたリポジトリのルートで実行します。新しいPCで `gh auth status` が未ログインなら `gh auth login --hostname github.com --web` を使えます。

```powershell
gh release download handoff-2026-12-01 --repo frtkng/cosmos-mock --pattern Cosmos-Sim-Auto-Continuous-12s.zip --pattern STUDY-RESULTS.md --pattern SHA256SUMS.txt --dir results/handoff --skip-existing
```

リリースIDは `464087210` です。将来ドラフト名やタグが変更された場合も、`gh api repos/frtkng/cosmos-mock/releases/464087210 --jq .tag_name` で現在のダウンロード用タグを取得できます。

Windows PowerShellで展開して開く例です。SHA-256は取得済みアーカイブにも照合できます。

```powershell
$zip = 'results/handoff/Cosmos-Sim-Auto-Continuous-12s.zip'
$expected = '036ab8a8b893c32c3ec5343cd21b519260229785f0420242798663aa3bfea460'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIPのSHA-256が一致しません' }
Expand-Archive -LiteralPath $zip -DestinationPath results/continuous-12s
Start-Process results/continuous-12s/index.html
```

macOS・Linuxでは同じ `gh release download` の後、`unzip results/handoff/Cosmos-Sim-Auto-Continuous-12s.zip -d results/continuous-12s` で展開できます。閲覧にはPythonもGPUも不要です。

| 添付ファイル | 用途 |
|---|---|
| `STUDY-RESULTS.md` | 今回の記録。条件、4本の実行ID、費用内訳、評価上の限界、次の検証案 |
| `Cosmos-Sim-Auto-Continuous-12s.zip` | 最新の4条件。各12秒の元映像、入力履歴、ロスレス住宅街WSM、比較プレイヤー、全検出CSV、固定版コードと実行パッケージ |
| `Cosmos-Sim-Auto-12s-Analysis.zip` | 最初の昼間道路の巻き戻し対末尾固定。先行車の入れ替わりをコマ送りできる比較ページ |
| `Cosmos-Sim-Auto-Lab.zip` | CPUモックの60分と故障試験の24秒。展開先の `sim-auto-lab/examples/hour/report.html` と `sim-auto-lab/examples/fault/report.html` |

非公開S3にも最新の4条件ZIPのコピーがあります。そちらの有効期限は2026年12月15日09:00 JSTです。GitHubの添付は別個に保存してあり、別PCでの復元にS3は使いません。実行結果はリポジトリの `results/` に展開するとGitの追跡対象から外れます。

## 次にやること

1. **保存済み映像で残ったずれを確認する。** 展開先の `early-tele.jpg` と `early-wide.jpg` から始め、`continuous/drive.mp4` と `continuous/controls.mp4` を同じ時刻に合わせます。出力フレーム `i` に対応するWSMは `i+1`。望遠は出力63～87番、広角は246～252番です。`detections.csv` で `case=continuous` の同一トラックを追い、枠のちらつき、WSM上の車両の有無、遮蔽を記録してください。実写の続きがなく区別できないものは「判定保留」と残します。
2. **次の長さは30秒を候補にする。** 住宅街には2,996枚の姿勢があります。新たな生成に進むなら同じシーンをそのまま伸ばせます。現行の4条件解析は360枚固定なので、先に対象フレーム数と集計窓を延長し、今回の12秒で従来値が再現するか確認します。[生成側](residential.py) ／ [比較側](compare_drives.py) ／ [集計側](drive_report.py)
3. **1時間試験の入力と費用を設計する。** 30 fpsの連続走行には出力108,000枚と初期条件を含むWSM 108,001枚が必要です。住宅街の約100秒を繰り返すと別の試験条件になります。長尺用には対応する走行記録と、WSMを必要な区間ごとに供給する処理が必要です。

**AWS予算は過去分を含む累計5,000円。** 記録済みのGPU計算料は2.031米ドル（1ドル160円換算で約325円）。税・ストレージ・ログ・転送は別です。次に有料試験を行うときは累計にそれらの余裕を含め、READMEの `quote` と実行期限で収まる構成を選びます。今回の実行先は `us-east-2`、`ml.g7e.4xlarge` 1台。東京リージョンの指定はありません。AWSを使う段階でのみ、新PCで認証するプロファイルは `ai-lab` です。
