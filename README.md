# Cosmos 3 Sim-Auto の 1 時間走行テスト

**別PCで作業を再開する方へ。** [引き継ぎメモ](HANDOFF.md)に、これまでの経緯、保存済み映像と測定結果の取得方法、次に調べる時刻、Codexに最初に貼る文をまとめています。

走行映像の広角・望遠を同期して再生し、先行車の位置や時刻の連続性を検証します。下の「手元で再実行する」で CPU モックの映像とレポートを生成できます。配布用 ZIP には生成済みの `examples/hour/report.html` と `drive.mp4` が入っています。ブラウザでレポートを開き、緑の目盛りを押すと、その分の映像と測定値に移動します。

### 検証結果

| 試験 | 結果 |
|---|---|
| AWS SageMaker・13秒の連続WSMから実モデルで12秒（2026-12-01 JST） | 広角・望遠とも9.967秒から末尾まで、入力に対応しにくい車両像が0.20秒以上続いた区間は0件。望遠の2.1～2.9秒など、別の時刻にはずれが残った。下記「連続走行の12秒」で4条件を比較 |
| AWS SageMaker・実モデル 12 秒（2026-11-30） | オハイオの `ml.g7e.4xlarge` で広角・望遠を同時生成。30 fps の 360 フレームを全数復号し、時刻の欠落は 0 件。広角の 10 ～ 12 秒に位置ずれ。追加の車両追跡は望遠でも境界前後の照合先の切り替わりを検出 |
| CPU 合成走行・60 分 | 30 fps、108,000 フレームを全数復号。時刻の欠落は 0 件。2 視点で毎秒先行車を照合し、要確認区間は 0 件 |
| 故障を入れた対照実験・24 秒 | 望遠の先行車だけを右に 42 ピクセル移動。12 秒から 16 秒に要確認区間を検出。配布用 ZIP の `examples/fault/report.html` で確認可能 |
| NVIDIA 公開入力での検出器の校正 | 同期した実写と WSM を 10 時刻 × 2 視点で照合。20 観測すべてで基準の IoU 0.25 を上回った。[校正結果](examples/reference-calibration.json) |
| 公開実写を複製した対照実験・20 秒 | 同じ 10 秒を再エンコードして繰り返すと、両視点とも 10 ～ 20 秒を「前周期と同じ映像の疑い」として検出 |
| AWS の実行環境 | AWS CloudFormation でテンプレートを検証。`quote cosmos` で実行先の AMI と GPU の単価を照会可能 |

NVIDIA の技術報告では、2 つの走行シーンの制御と説明文を繰り返し、生成履歴を維持した 1 時間の映像で DOVER・ACM・TSE・CSE-5 に持続的な悪化を認めなかったと報告しています。個々の物体の外観や物理的なもっともらしさが長時間で低下する場合にも言及しています。今回のモックでは、先行車の位置、移動、2 視点での見かけの大きさを、時刻を特定して検討できます。[NVIDIA 技術報告・図 27 と 7.4 節](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf)

## 手元で再実行する

Windows の PowerShell でこのリポジトリのルート、または ZIP から展開した `sim-auto-lab` フォルダーに移動して実行します。ランチャーは Python 3.11～3.13 またはこの Codex 環境の Python を使い、初回に依存パッケージを取得します。モックは CPU で動きます。実行ごとに新しい出力先を指定してください。

```powershell
.\lab.cmd mock --seconds 3600 --out runs\hour-01
.\lab.cmd mock --seconds 24 --fault jump --out runs\fault-01
```

結果は指定先の `report.html` です。故障の種類は `jump`（片側の位置ずれ）、`disappear`（片側で消失）、`freeze`（両側で静止）から選べます。故障検出時は終了コード 2 とレポートを返します。Linux・macOS では、同じ引数を `uv run --python 3.12 run.py` に渡します。

## AWS で本物の Sim-Auto を起動する

例では東京リージョンを使います。AWS SDK が利用できる認証を用意し、G 系オンデマンドの空きクォータが 8 vCPU 以上あることを確認してください。実行ロールには CloudFormation、今回の VPC・EC2・IAM ロールとインスタンスプロファイル・Scheduler・S3 の作成と削除、ロールの引き渡し、および結果の読み出し権限が必要です。価格表示には `pricing:GetProducts` を使います。名前付きプロファイルは `aws` の直後に `--profile プロファイル名` として指定します。[G7e の仕様](https://aws.amazon.com/ec2/instance-types/g7e/) ／ [EC2 のクォータ](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html)

個人の AWS アカウントで IAM ユーザーを使う場合は、AWS CLI v2.32 以降で `aws login --profile cosmos-lab --region ap-northeast-1` を実行し、ブラウザでそのユーザーとしてサインインできます。次の例では `lab.cmd aws` の直後に `--profile cosmos-lab` を加えて、その一時認証を使えます。[AWS CLI のブラウザログイン](https://docs.aws.amazon.com/ja_jp/cli/latest/userguide/cli-configure-sign-in.html)

**構成と料金。** 最初の行はオフラインで構成を表示します。2 行目は AWS の AMI、提供 AZ、EC2 の時間単価、指定時間での計算料金を照会します。この 2 つの操作でリソースは作成されません。

```powershell
.\lab.cmd aws plan cosmos --seconds 3600
.\lab.cmd aws --region ap-northeast-1 quote cosmos --seconds 3600
```

**実行。** 最初のコマンドは 12 秒を生成し、ダウンロードから初回推論、10 秒の入力周期をまたぐ生成、採点、結果回収までを試します。2 行目は独立した新しい実験として 1 時間分を生成します。どちらも有料の GPU を 1 台起動します。

```powershell
.\lab.cmd aws --region ap-northeast-1 run cosmos --seconds 12
.\lab.cmd aws --region ap-northeast-1 run cosmos --seconds 3600
```

コマンドは完了を待機し、`results/<実行ID>/report.html`、MP4、判定 JSON、時系列 CSV、生成ログを取得して、ジョブ用スタックを削除します。Linux では `.\lab.cmd aws` を `uv run --python 3.12 cloud.py` に置き換えます。CPU のみで同じ AWS 経路を試す場合は `run mock --seconds 24` を使えます。

### SageMaker で 12 秒の映像を生成する

SageMaker の単発トレーニングジョブで、同じモデルと入力を使って推論します。以下は 12 秒の実測に使った米国東部（オハイオ）の構成です。`--region` を省略した場合はバージニア北部になります。GPU は `ml.g7e.4xlarge` 1 台で、AWS が提供する CUDA 13 コンテナをイメージダイジェストで指定します。`quote` は時間単価を照会し、`run` がジョブを起動します。プロファイル名は各自の設定に合わせてください。

```powershell
.\lab.cmd sagemaker --profile cosmos-lab --region us-east-2 quote --seconds 12 --max-hours 1
.\lab.cmd sagemaker --profile cosmos-lab --region us-east-2 run --seconds 12 --max-hours 1
```

2026-11-30 の実測では、2 視点各 832 × 480 の映像を 23 チャンク連続で生成しました。映像生成とエンコードに 47.1 秒、起動処理を含む成功ジョブの課金対象時間は 290 秒でした。時間単価 4.9977 米ドルで成功ジョブの GPU 料金は約 0.40 米ドル、環境構築時の再試行 2 回を含む合計は約 0.80 米ドルです。いずれも税、ストレージ、転送費を除く概算です。

自動判定は `REVIEW` でした。10 秒の走行入力が先頭に戻った後、広角で先行車の基準枠と検出枠の重なり（IoU）が 10 秒で 0.149、11 秒で 0.000 となり、しきい値の 0.25 を下回りました。同じ時刻の望遠は 0.601 と 0.572 でした。実モデルの 1 時間連続生成は未検証です。

EC2 とは別の SageMaker training job usage クォータを使用します。ジョブの実行時間と待機時間をそれぞれ制限し、完了時に SageMaker が GPU を解放します。`results/<ジョブ名>/sagemaker.json` に AWS が返した課金対象秒数を、`request.json` に照会時の時間単価を記録します。監視を再開するには同じプロファイル・リージョンで `run` 以下を `wait ジョブ名` に置き換えます。保管バケットは 14 日でオブジェクトを失効し、`SimAutoSageMakerRuntime` スタックの IAM ロールは同じリージョンの次回の試験で再利用できます。[SageMaker API の停止条件](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html)

容量待ちを減らすには、`quote` と `run` に同じ `--fallback-instance ml.g7e.2xlarge --fallback-instance ml.g7e.8xlarge` を加えます。SageMaker が候補から確保できた 1 台を選びます。見積もりには最も高い候補の単価を使います。[SageMaker のインスタンス優先リスト](https://docs.aws.amazon.com/sagemaker/latest/dg/train-instance-preferences.html)

`ml.g7e.12xlarge` を明示的に候補に加えると 2 GPU 搭載機も対象になります。このワーカーは先頭の GPU 1 枚で推論します。`ml.g6e.4xlarge` は L40S の小容量構成を試すための選択肢で、NVIDIA が公表する 80 GB 以上の VRAM 要件を下回ります。`run.json` に実際の GPU 名・総メモリ・テンソル割り当てのピークを保存します。起動処理で失敗した場合は `training.log` に SageMaker のコンテナログを回収します。[NVIDIA の動作要件](https://github.com/NVIDIA/flashdreams/tree/018a4ee9e792d45b1b6336ebdc4fc451090640df/integrations_v2/cosmos3_nano_sim_auto)

### 10 秒境界で車両が増えて見える現象を再現する

WSM は NVIDIA の `nvidia/Cosmos3-Nano-Transfer-Auto` が配布する `daytime_scene/wsm` の前方広角 120°・望遠 30°の MP4 です。どちらも 1280 × 720、30 fps、300 枚で、左右を合わせて 10 秒分の同期した入力です。Sim-Auto の生成重み、両カメラの冒頭実写各 1 枚、同梱の視点別キャプションを使いました。以降の実写は照合に使います。[入力サンプルの固定版](https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto/tree/29c7f8ca0ee0c22b94dfadaae56f3ea8ee46d409/assets/sample_data/daytime_scene) ／ [ファイル別の SHA-256](assets.py)

元試験の `loop` は出力 298 番（9.933 秒）から 299 番（9.967 秒）に移るところで、入力が 299 番から 0 番に戻ります。先行車の WSM 後面中心は 1 フレームで広角 13.0 px、望遠 55.5 px 移動しました。10 秒の素材内の通常の最大はそれぞれ 1.8 px と 4.6 px です。11 秒の望遠では、境界前から追える車両像と、巻き戻した WSM の位置で照合された車両像が別々に検出されました。毎秒最良の枠だけを見る元の評価は、この入れ替わりを検出しません。

対照試験の `hold` は初期画像・シード・文章・モデル・GPU をそろえ、入力の末尾だけを固定します。WSM の参照式は出力フレームを 0 始まりの `i` として、元試験が `(i+1) % 300`、対照が `min(i+1, 299)` です。以下は各 15 分の実行期限での再現例です。AWS CLI のプロファイル名を手元の設定に合わせてください。

9.967 秒以降の望遠の 22 観測では、境界前から追跡した枠と、その時刻の先行車 WSM に最も重なる枠が、元試験で 22 回すべて分離し、末尾固定では 22 回すべて一致しました。11 秒の広角の先行車 IoU は元試験で 0.000、対照で 0.835 でした。末尾固定は位置の飛びを除く対照で、この先の自然な走行や個体 ID の正解は含まれていません。

```powershell
$imageDigest = 'sha256:86fbaa7cef705829a5cb92de9abca974817ca8b274b3b3d978cc2778b458ee67'
.\lab.cmd sagemaker --profile cosmos-lab --region us-east-2 --results results\loop run --seconds 12 --instance ml.g7e.4xlarge --wsm-end loop --image-digest $imageDigest --max-hours 0.25
if ($LASTEXITCODE -notin 0,2) { throw "Loop job failed" }
$loop = (Get-ChildItem -Directory results\loop | Sort-Object Name -Descending | Select-Object -First 1).FullName
.\lab.cmd sagemaker --profile cosmos-lab --region us-east-2 --results results\hold run --seconds 12 --instance ml.g7e.4xlarge --wsm-end hold --image-digest $imageDigest --max-hours 0.25
if ($LASTEXITCODE -notin 0,2) { throw "Hold job failed" }
$hold = (Get-ChildItem -Directory results\hold | Sort-Object Name -Descending | Select-Object -First 1).FullName
.\lab.cmd inspect-wsm --loop $loop --hold $hold --out results\wsm-comparison
```

結果は `results/wsm-comparison/index.html`。望遠と広角を切り替え、元試験・対照・入力 WSM・同位相の参照実写をコマ送りで確認できます。記録済みの 2 ジョブがあれば最後のコマンドだけで再解析できます。Linux・macOS では `uv run --python 3.12 inspect_wsm.py --loop <元試験フォルダー> --hold <対照フォルダー> --out <出力先>` を使います。解析用の配布 ZIP では `runs/loop` と `runs/hold` に必要な実行記録を収録しています。

### 連続走行の12秒を再現する

前回使った NVIDIA Transfer-Auto の昼間道路サンプルには10秒までの映像が入っています。今回の12秒には NVIDIA OmniDreams の住宅街 `clipgt-residential-iter1500` を使用しました。記録されている2996枚のカメラ姿勢、3D車両軌跡、レンズ校正から公式Ludusレンダラーで冒頭390枚（30 fps、13秒）のWSMを作成しています。広角・望遠の初期画像はこの住宅街に対応したNVIDIA FirstFrameGenの各1枚、文章は付属プロンプトです。前回は別の道路の冒頭実写とカメラ別の文章を使いました。[固定版の住宅街素材](https://huggingface.co/datasets/nvidia/omni-dreams-scenes/tree/f43878c19e2a897819ad18d7c7bbd10da7c348ce/scenes/synthetic-first-frames) ／ [公式レンダラー](https://github.com/NVIDIA/flashdreams/blob/018a4ee9e792d45b1b6336ebdc4fc451090640df/integrations_v2/cosmos3_nano_sim_auto/impl/conditioning/ludus_controls.py)

住宅街で連続入力と巻き戻しの2本を生成しました。モデル、FlashDreams、BF16・4段推論、シード0、コンテナ、AWSインスタンスは前回と同じです。住宅街の2本は、入力の元画素、初期画像、プロンプトのハッシュまたは内容も一致します。連続条件では実際の入力呼び出しが0～360番を順番に読み、出力0～359番が入力1～360番に対応します。巻き戻し条件では出力299番（9.967秒）の入力が0番に戻ります。収録の検証は両視点の全フレームの時刻とロスレスWSMの画素列を照合します。

```powershell
$digest = 'sha256:86fbaa7cef705829a5cb92de9abca974817ca8b274b3b3d978cc2778b458ee67'
.\lab.cmd sagemaker --profile ai-lab --region us-east-2 --results results\residential-continuous run --scene residential --wsm-end continuous --seconds 12 --instance ml.g7e.4xlarge --image-digest $digest --max-hours 0.5
.\lab.cmd sagemaker --profile ai-lab --region us-east-2 --results results\residential-loop run --scene residential --wsm-end loop --seconds 12 --instance ml.g7e.4xlarge --image-digest $digest --max-hours 0.5
```

上の2本は有料です。実測でそれぞれ300秒と294秒が課金対象となり、GPU計算料は2本で0.825米ドルでした。再生と保存済み映像の再解析は手元のCPUでできます。

全4本を同一の道路領域 (60,144)～(772,456) で測定しています。YOLOXが車・バス・トラックと判定した枠の中央60%で、同時刻の入力WSMの車両色が10%未満の枠を計数します。10 Hzと境界周辺・末尾の追加時刻で検出し、IoU 0.30以上でつながる同じ候補で0.20秒以上続く場合に1区間と数えます。画面端に触れる枠、幅12 px・高さ10 pxのどちらかを下回る枠、自車ボンネットに相当する下端の広い枠を除外します。住宅街では実際の3D軌跡もカメラごとに投影し、検出位置・移動量と照合します。隠れた車や遠く小さい車、WSMの注釈漏れがあるため、この集計から実際に増えた車の台数は確定できません。

9.967秒から末尾までの22時刻で、入力との対応が弱い像が続いた区間を集計しました。括弧内は入力との対応が弱かった検出枠数／全検出枠数です。

| 入力 | 広角120° | 望遠30° |
|---|---:|---:|
| 住宅街・連続 | 0区間（1/154） | 0区間（3/178） |
| 同じ住宅街・10秒巻き戻し | 2区間（24/143） | 4区間（46/228） |
| 前回の昼間道路・10秒巻き戻し | 0区間（2/81） | 3区間（42/210） |
| 前回の昼間道路・末尾固定 | 0区間（2/72） | 0区間（0/88） |

住宅街の巻き戻しで入力上のカメラ位置が1コマで140.076 m戻る一方、同じ箇所の連続入力では0.4615 m進みます。巻き戻し先のWSMで対象トラックが見えなくなった後も、生成された望遠映像にはトラックが残り、手前に別の車両像が現れました。境界前の冒頭9秒の道路領域では、住宅街2本の生成画素の平均絶対差は両視点とも0.0000でした。連続入力でも望遠2.1～2.9秒の暗い車両像、広角8.2～8.4秒の遠方車両の位置にはずれが見られました。遮蔽を除く境界後16時刻で、特定のトラックの投影位置に検出を照合できたのは広角0回、望遠15回です。

試験結果のZIPを展開し `index.html` を開くと、広角・望遠の比較映像、入力と生成映像のコマ送り、CSV、元の12秒のMP4を確認できます。付属の `aws-bundles` には各ジョブに実際に送信したソースアーカイブと起動スクリプトがあります。AWS上の非公開コピーは実行アカウントから14日間取得できます。別PCでこのリポジトリを開き、そのPCでAWSのプロファイルを用意して実行してください。

```powershell
.\lab.cmd sagemaker --profile ai-lab --region us-east-2 download-comparison sim-auto-20261130-230858-c680ddec
Expand-Archive .\Cosmos-Sim-Auto-Continuous-12s.zip -DestinationPath .\comparison
Start-Process .\comparison\index.html
```

ZIPの展開先から次のコマンドを実行すると、同梱した4本の映像から測定値と比較ページを再生成します。初回は固定版の検出器と入力素材を取得します。AWSの認証は不要です。

```powershell
.\code\lab.cmd compare-drives --continuous .\continuous --residential-loop .\residential-loop --previous-loop .\previous-loop --previous-hold .\previous-hold --out .\reproduced
```

### EC2 ジョブの時間と片付け

- 実モデルは `g7e.2xlarge` 1 台（8 vCPU、RTX PRO 6000 Blackwell 96 GB）、CPU モックは `c7i.large` 1 台を使います。ジョブごとに新しい環境を作るため、ダウンロード・初期化時間も課金対象です。映像の 60 分と AWS での経過時間は別々に計測します。EBS、パブリック IPv4、S3、転送費は EC2 単価に加算されます。
- GPU の実行期限は短い試験で 2 時間、60 秒超の試験で 8 時間、CPU は 1 時間です。`--max-hours` で変更できます。処理終了時に EC2 が自身を終了します。期限時には OS タイマーと AWS 側の EventBridge Scheduler からも終了を要求します。ストレージと転送も含む請求額は AWS で確認してください。
- 待機端末を閉じる場合は `run` に `--detach` を追加します。再開は `.\lab.cmd aws --region ap-northeast-1 wait 実行ID`、実行中のジョブも含めて終了・撤去する操作は `.\lab.cmd aws --region ap-northeast-1 clean 実行ID` です。再開されなかったジョブのネットワーク等も `clean` で削除できます。
- 専用 S3 バケットは非公開、オブジェクトの保存期間は 14 日です。`runs/<実行ID>/request.json` に AMI ID と AZ 等、`status.json` に進行段階、`worker.log` にワーカーのログを保存します。失敗時は、取得できたログを `results/<実行ID>/` に残します。GPU 在庫不足の場合は同じリージョンの別の提供 AZ を `--az` で指定できます。
- `run` または `quote` に `--az auto` を加えると、デフォルト VPC のパブリックサブネットから EC2 が配置先を選びます。インターネットゲートウェイへのルートがあるデフォルト VPC で使えます。ジョブごとに受信ポートを閉じたセキュリティグループを作成します。
- 共用の保管スタック `SimAutoLabArtifacts` は以後の実験でも使います。プロジェクトを撤去する際は必要な結果をダウンロードし、ジョブをすべて終了してから保管スタックを削除します。バケットには保持設定があるため、保管自体を終了する際に AWS コンソールから空にして削除します。

## 実モデルで何を測るか

対象は 11 月に発表された `nvidia/Cosmos3-Nano-Sim-Auto` です。公開 `daytime_scene` の 2 台の前方カメラを使い、1 視点 832 × 480、30 fps、RGB、シード 0、4 段のサンプラーで生成します。[NVIDIA の発表](https://huggingface.co/blog/nvidia/cosmos-interactive-world-simulation) ／ [公式モデルカード](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto)

広角・望遠それぞれの初期実写を 1 枚だけ与え、300 フレームの WSM と対応する各カメラの説明文を繰り返します。NVIDIA FlashDreams の `ChunkRollout` を 1 個生成し、各カメラの制御エンコーダー、rolling K/V cache、映像デコーダーの状態を同じプロセスで引き継ぎます。初期条件の 1 枚は出力から除き、指定した秒数分を 2 視点同時に生成します。12 秒なら各 360 枚、1 時間なら各 108,000 枚です。各チャンクの潜在フレーム範囲と直前の履歴を記録し、欠落やリセットがあれば収録を無効と判定します。入出力の全 1 時間分を GPU メモリに置く必要はありません。[FlashDreams の実装](https://github.com/NVIDIA/flashdreams/tree/018a4ee9e792d45b1b6336ebdc4fc451090640df/integrations_v2/cosmos3_nano_sim_auto)

| 観測対象 | 頻度 | 要確認の条件 |
|---|---|---|
| 映像・生成履歴の連続性 | 全フレーム、全チャンク | 長さ、PTS、連番、潜在フレーム範囲、4 段の推論履歴等に不整合 |
| 先行車の位置と持続性 | 毎秒、両視点 | WSM の車両後面矩形と生成 RGB の車体検出矩形の IoU が 0.25 未満。車両未検出も含む |
| 2 視点の車幅 | 両視点で車を照合できた秒 | 各視点で観測幅を WSM 幅で割り、望遠と広角の比の対数の絶対値が 0.55 超 |
| 位置変化・時間的な劣化 | 毎秒、冒頭・末尾の各 5 分 | 位置誤差の秒間変化が基準車幅の 1 倍超、または IoU 中央値が 0.20 超低下 |
| 静止・急変・出力の反復 | 静止と急変は全フレーム、反復は毎秒 | 縮小輝度の隣接差が 0.10 未満で 30 フレーム継続、平均差が 38 超、または前の入力周期とほぼ同一（差 1.0 未満）の映像が 10 観測連続 |

輝度差は 8 ビット画素の平均絶対差です。制御を巻き戻す境界では急変を別集計し、境界をまたぐ移動誤差を除外します。`samples.csv` に各秒の基準・検出矩形の座標とスコア、`windows-4s.csv` と `minutes.csv` に 4 秒窓と 1 分平均を記録します。GPU 実行後は `controls.mp4` で同じ視点の WSM も確認できます。生成映像の 0 秒は入力のフレーム 1 に対応します。

判定は `WITHIN_LIMITS`（この指標の基準内）、`REVIEW`（映像の確認が必要）、`INVALID`（収録または履歴が不完全）、`INCONCLUSIVE`（公開実写に対する校正不足）です。1 時間の収録成立は `one_hour_coverage`、合成か実モデルかは `mode` で確認できます。実写でも各カメラで 10 時刻中 8 時刻以上を照合できることを校正条件としています。[使用した YOLOX 検出器](https://huggingface.co/opencv/object_detection_yolox)

しきい値はこのモック用です。自動判定で異常を検出した時刻から、車両の取り違えや検出器の見落としを目視で確認できます。衝突力、接地力、遮蔽中の物体同一性、LiDAR との整合性はこの試験の測定範囲外です。論文と条件が異なる点は、昼間の 1 シーン、RGB 2 視点、独自の車両追跡指標を使うことです。

## 構成ファイル

| ファイル | 用途 |
|---|---|
| `infra/artifacts.yaml`、`infra/job.yaml` | AWS CloudFormation。保管バケット、VPC、サブネット、受信ポートを閉じた EC2、IAM、自動終了スケジュール |
| `cloud.py`、`worker.py` | 起動、待機、回収、終了。ワーカーは実行別の S3 プレフィックスに書き込み |
| `smjob.py`、`infra/sagemaker-role.yaml`、`infra/sagemaker-entry.sh` | SageMaker の単発 GPU ジョブ、実行ロール、コンテナの起動処理 |
| `gpu.py`、`assets.py` | モデル・入力・推論エンジンのリビジョンを固定。入力サンプルと検出器の SHA-256 を照合 |
| `mock.py`、`evaluate.py`、`vision.py` | 合成走行、保存した MP4 の全数検証、WSM と出力画像の車両照合 |
| `test_lab.py` | 短い動画、欠落したチャンク、途中の履歴リセット、位置ずれ・静止の回帰試験 |
| `inspect_wsm.py`、`wsm-report.html.in` | 巻き戻しと末尾固定の対照解析、同期した比較映像、車両追跡、再現条件の HTML |
| `residential.py`、`residential_tracks.py` | 記録済みの住宅街からWSMを描画し、入力番号・画素列・3D車両のカメラ座標を検証 |
| `compare_drives.py`、`drive_report.py`、`continuous-report.html.in` | 4条件で車両と入力を照合し、広角・望遠の比較映像、CSV、HTMLを生成 |
