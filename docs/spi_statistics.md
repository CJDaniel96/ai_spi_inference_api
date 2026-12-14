# SPI 統計

統計只讀取 `backup_output_root/YYYY-MM-DD/job_id/ai_result/run.json` 及同行 `manifest.json`，不依賴 SQLite、state_root 或 history_root，也不修改輸入或觸發回傳。

```bat
spi_statistics.bat --output reports
spi_statistics.bat --start-date 2026-11-13 --end-date 2026-11-15 --output reports
```

也可執行 `python -m app.tools.spi_statistics --config config/ai_server.json --output reports`。

- `jobs.csv`：每個時間戳資料夾最近一批處理一列，包含 job_id、run_id、狀態、階段時間、耗時、實際回傳結果數量、影像備份與 MiNiFi 匯出狀態。
- `deliveries.csv`：每份 CSV 每次回傳嘗試一列，包含起訖時間、耗時、狀態、錯誤、雜湊、來源完成標記與改名時間。
- `summary.csv`：執行次數、成功／失敗／部分成功／不明次數、回傳 PASS／FAIL 數量、平均回傳耗時與待匯出數。

`--start-date` 和 `--end-date` 依備份根目錄下一層的 `YYYY-MM-DD` 資料夾名稱篩選，包含起日與迄日。省略其中一端時，該端不設限。兩端都省略就統計全部日期。`--date` 可單獨查詢一天。例如備份在 `2026-11-13`，即使 AI 在 `2026-11-14` 才首次發現，仍會列入 `2026-11-13` 的統計。

同一份 CSV 取消 `_DONE` 後重新處理，會有新的 `run_id`，並更新同一個 `ai_result/run.json`。統計取目前報告中的最近一批。PASS／FAIL 只計算已確認回傳的 CSV。

結果 manifest 依報告同行路徑讀取，整份備份搬移後仍可統計；先前使用 run_id 子目錄的報告與沒有 ai_result/run.json 的舊備份不會混入新版統計。報告內容損壞時工具會報錯，請保留原檔核對。

## 直接統計 manifest 的 AI 判定

若要分析 NG 偏多，可使用獨立、只依賴 Python 標準函式庫的工具。不需要模型、GPU、run.json 或專案套件；可單獨複製 `app/tools/manifest_statistics.py` 到遠端執行：

```bash
python app/tools/manifest_statistics.py /path/to/backup --output reports/ai_results
python app/tools/manifest_statistics.py /path/to/backup --start-date 2026-11-01 --end-date 2026-11-16 --output reports/ai_results
```

Windows 範例：

```bat
python app\tools\manifest_statistics.py "D:\SPI\backup" --output "D:\SPI\reports\ai_results"
```

遞迴讀取所有 `manifest.json`，也接受單一 manifest 路徑。輸出目錄必須在輸入備份目錄之外；工具不修改備份或觸發推論、回傳。每次執行覆寫輸出目錄內同名統計 CSV，使用 UTF-8 BOM，方便 Excel 開啟。

- `summary.csv`：all／normal／fallback 各自的 manifest 數、CSV 數、OK、NG 與 NG 百分比。
- `daily.csv`：按 manifest 的 `created_at` 台灣日期分組，相同三種統計；日期篩選包含起迄日。
- `ng_reasons.csv`：正常判定的缺陷種類、保護性 NG 原因，各自按 NG 數計算占比。
- `manifests.csv`：逐份 manifest 統計與來源路徑，可追查 NG 偏多的工作。
- `errors.csv`：讀取失敗、格式不支援、數量不一致等問題；這些 manifest 整份跳過，不混入統計。若有錯誤或沒有符合條件的有效 manifest，程式回傳 exit code 1，否則為 0。

統計單位為 `csv_results[].result_codes` 的判定列：22=OK、23=NG，不是資料夾數或原始影像檔數。`normal` 是正常完成的整體品質判定（YOLO 加量測規則），不代表只有 YOLO；`fallback` 是逾時、輸入異常、影像數超限等保護性結果，應分開觀察。

缺陷種類取自 `counts`；未記錄原因的 NG 列列為 `unspecified_ng`。目前規則只記錄首個不通過原因，不代表該列所有可能缺陷。manifest 無法區分同一缺陷是否為誤判，仍需人工複核。工具不檢查回傳狀態，因此與舊工具的「已回傳」統計口徑不同。

每個檔案計算一次：若輸入內同時包含複製備份或舊的 run_id 目錄，會一併計入，請只指定欲分析的備份範圍。現行系統會覆寫同一工作最新一批的 manifest，因此無法從此工具還原被覆寫的歷史批次。

### NG 類別統計

`ng_categories.csv` 統計正常判定的 NG 類別，包含原始類別 `category`、中文名稱 `category_zh`、數量 `ng_count` 與占正常 NG 列數的百分比 `pct_of_normal_ng`，按數量由高到低排序。包含短路／橋接、異物、缺錫、少錫、髒污、錫膏塌陷、量測超限與錫膏偵測數量異常等。未知類別保留原名稱。

同一列若記錄 `Bridge,Foreign_object`，會分別計入 Bridge 和 Foreign_object 各一次；因此類別數量總和可能大於正常 NG 列數，占比總和也可能超過 100%。原始組合仍保留在 `ng_reasons.csv`。保護性 NG 不納入缺陷類別，請看 `ng_reasons.csv` 的 fallback 項目。只統計 manifest 已記錄的原因，無法推導未執行的後續規則。

## 量測超限分布統計（每 5 單位）

使用 `app/tools/measurement_statistics.py` 統計「影像外觀 AI 判 OK，但 CSV 的體積、面積、高度或位移超限」的影像數。此工具只依賴 Python 標準函式庫，可以單獨複製到有 Python 3.12 的電腦執行。

Windows 在專案目錄執行：

```bat
measurement_statistics.bat "D:\SPI\backup" --start-date 2026-11-01 --end-date 2026-11-24 --output "D:\SPI\reports\measurement_statistics.csv"
```

直接執行 Python，或將這支檔案單獨複製到其他電腦：

```bash
python app/tools/measurement_statistics.py /path/to/backup --start-date 2026-11-01 --end-date 2026-11-24 --output /path/to/reports/measurement_statistics.csv
```

日期依 manifest 的 `created_at` 轉為台灣時間（UTC+8），**包含起日與迄日**；不是影像檔名或來源資料夾日期。省略起日或迄日，該端便不限制。backup 可指定整個備份根目錄、其中一天的資料夾，或單一 `manifest.json`。輸出檔案必須放在輸入備份範圍之外。

### 資料來源與計數方式

1. 遞迴尋找 `manifest.json`，依日期選取 `outcome=normal` 的紀錄；`fallback` 保護性 NG 不納入量測統計。
2. 依 `csv_results[].processed_csv` 讀取相對路徑；若檔案已由 MiNiFi 搬移，改讀同行 `exported` 中的同名 CSV。整份 backup 搬移後仍適用。
3. 檢查 CSV 列數、`is_pass` 是否與 manifest 的 `result_codes` 一致，並讀取 `ai_rule_checks` 中 `yolo_obb.passed=true` 確認影像 AI 判 OK。最終 `is_pass=23` 可以是量測 NG，不會因此排除。
4. 預設 `--mode all`。新備份從 `ai_rule_checks` 讀取實際套用的體積與面積門檻及量測值。舊備份依該列原始 CSV 量測與門檻重算體積、面積、高度及位移。同一影像可在多個項目各計一次，因此各項合計可能大於 NG 影像數。

如果只需要原始判定記錄的**第一個 NG 項目**，加上 `--mode first-failure`。此模式只分析 `ai_failed_rule` 指定的項目。新備份的判定順序為體積、面積，舊備份另含高度、位移。

| 舊備份項目 | 量測欄位 | 門檻欄位 | 超限量計算 |
|---|---|---|---|
| 體積 volume | `insp_vol` | `vol_l_ng`、`vol_h_ng` | 低於下限：下限 − 量測值；高於上限：量測值 − 上限 |
| 面積 area | `insp_area` | `area_l_ng`、`area_h_ng` | 同上 |
| 高度 height | `insp_hei` | `hei_l_ng`、`hei_h_ng` | 同上 |
| 位移 shift | `insp_x`、`insp_y` | `shift_x_ng`、`shift_y_ng` | `max(abs(X) − X門檻, abs(Y) − Y門檻)` |

新舊規則的上下限都包含邊界。舊備份的體積、面積、高度以兩個 CSV 門檻的較小值及較大值為上下限。百分比量測的超限量以百分點計，例如上限 150、量測 156，超限量為 **6 個百分點**。舊備份的位移以 **mm** 計，負位移先取絕對值。X/Y 都超限時只計一張，以較大超限量分組，歸入 `high_ng_count`。

### 分組與小數

預設組距 `--bin-width 5`，以**超過門檻多少**分組，不是以原始量測值分組。使用 Decimal 保留小數，不先四捨五入：

| CSV 的 bin_range | 判斷方式 | 整數數據對應範例 |
|---|---|---|
| `(0,5]` | 0 < 超限量 ≤ 5 | 1～5；超限 0 代表 OK，不計 NG |
| `(5,10]` | 5 < 超限量 ≤ 10 | 6～10 |
| `(10,15]` | 10 < 超限量 ≤ 15 | 11～15 |

例如高度上限 150，量測 154.8 計入 `(0,5]`，155 計入 `(0,5]`，155.1 或 156 計入 `(5,10]`；下限 50、量測 44，也計入超限量 6 的 `(5,10]`，但屬於 `low_ng_count`。

位移若也用 5 mm 分組，通常會集中在第一組；需要更細的位移分布，可另外設定組距，例如 **0.005 mm（5 µm）**：

```bat
measurement_statistics.bat "D:\SPI\backup" --start-date 2026-11-01 --end-date 2026-11-24 --bin-width 5 --shift-bin-width 0.005 --output "D:\SPI\reports\measurement_statistics.csv" --details "D:\SPI\reports\measurement_details.csv"
```

### 輸出 CSV 與製圖

`--output` 指定的主檔每個項目、每個超限區間一列，包含：

| 欄位 | 用途 |
|---|---|
| `metric`、`metric_zh` | 英文項目與中文名稱 |
| `unit` | 原始量測單位：`%` 或 `mm` |
| `bin_index` | 從 1 開始的區間順序，供數值排序 |
| `bin_range` | 例如 `(0,5]`、`(5,10]`，可作為圖表 X 軸 |
| `excess_gt`、`excess_le` | 超限區間下界（不含）與上界（包含） |
| `low_ng_count` | 低於下限的影像數 |
| `high_ng_count` | 高於上限的影像數；位移表示絕對位移超限 |
| `ng_count` | 該區間總數，可作為圖表 Y 軸 |

各項從第一組輸出到該項最大的有資料區間，中間沒有資料的區間填 0；整項沒有超限時，保留第一組 0。Excel 可篩選 `metric_zh=高度`，按 `bin_index` 排序，以 `bin_range` 為 X 軸、`ng_count` 為 Y 軸建立柱狀圖；也可將 `low_ng_count`、`high_ng_count` 做堆疊圖。

另會產生同目錄的 `<主檔名>_errors.csv`，記錄 manifest、CSV 名稱、資料列號與錯誤。可選的 `--details` 檔案則每張影像、每個超限項目一列，保留影像名稱、量測值、門檻、超限量與分組；位移另附 X/Y 值與各軸門檻。CSV 全部使用 UTF-8 BOM，方便 Excel 開啟，每次執行覆寫同名檔。

終端機會列出符合日期的 manifest 數、跳過的 fallback 數、有效／異常 CSV 數、影像外觀 OK／NG 列數、異常列數、量測 NG 影像數（`numeric_ng_images`）及各項超限次數合計（`numeric_ng_events`）。缺少 CSV、列數或結果碼不一致時整份 CSV 排除；缺少 AI 判定記錄、數值無效、量測與最終判定不一致時整列排除，避免部分計入。只要有錯誤，或沒有可分析的影像 AI OK 資料，exit code 為 1；仍會輸出 CSV，請先核對錯誤及涵蓋數量。

manifest 本身不含逐列量測數據，必須保留它對應的 processed／exported CSV。工具只讀備份，不執行推論或修改回傳。每份找到的 manifest 各計一次；相同備份若複製多份放在搜尋範圍內會重複計數，請指定單一備份範圍。現行系統覆寫的舊批次無法還原。

## 元件面積閾值試算

`app/tools/component_area_statistics.py` 直接解析 exported CSV 的 `component_name` 與 `insp_area`，用輸入的面積上下限重新統計 OK／NG。只依賴 Python 標準函式庫，可單獨複製這支程式到遠端執行；不需要模型、GPU 或 manifest，也不修改 CSV、系統規則或機台回傳。

例如試算 **U0500、U0900** 的面積範圍 **40～160%**，在專案目錄執行：

```bat
component_area_statistics.bat "D:\AI_SPI\sfcTemp\2026-11-13" --component U0500 U0900 --low 40 --high 160 --output "D:\SPI\reports\area_40_160"
```

或直接用 Python：

```bash
python -m app.tools.component_area_statistics /path/to/backup/2026-11-13 --component U0500 U0900 --low 40 --high 160 --output /path/to/reports/area_40_160
```

單獨複製程式時，改用 `python component_area_statistics.py ...`，其他參數相同。若只查一個元件，使用 `--component U0500`。

### 輸入與判定方式

- 輸入可為單一 CSV、一個 `exported` 資料夾，或包含多個工作目錄的 backup／日期目錄。指定 backup 時，遞迴尋找其中的 `exported` 資料夾，只讀取裡面的 CSV，不混入原始、processed 或 returned CSV。
- 如果輸入目錄內沒有 `exported` 子目錄，視為平鋪的 CSV 集合，讀取直接下一層的 CSV；可用來分析另外複製出來的 exported 檔。支援 `.csv`、`.CSV`。
- CSV 以 UTF-8（可帶 BOM）、逗號分隔讀取。`component_name` 去除前後空白後精確比對，區分大小寫；`U0500` 不會誤計 `U05000`。
- 上下限包含邊界：`low <= insp_area <= high` 為 OK；低於下限或高於上限為 NG。40、160 都算 OK，39.999、160.001 算 NG。用 Decimal 保留數值精度，不先四捨五入再判定。
- `--low`、`--high` 是百分比數值，例如 `40`、`160`，不加 `%`。需要 `0 <= low <= high`；上下限相同時，只接受等於該值的資料。
- 每份 CSV 的每個符合元件名稱的資料列各計一次，不以影像名稱自動去重。請勿把相同備份的多份複本放在同一搜尋範圍內。

### 全部面積值，或只統計 AI 外觀 OK

**預設不篩選 AI 結果**：只看符合元件的面積值，原本的 `is_pass` 不影響新的面積 OK／NG，因此也可能包含原本外觀 NG 或保護性結果中的量測值。這適合檢視整個元件的面積分布。

若要對應「通過 AI 外觀後，被面積判為 NG」的統計範圍，加上 `--appearance-ok-only`：

```bat
component_area_statistics.bat "D:\AI_SPI\sfcTemp\2026-11-13" --component U0500 U0900 --low 40 --high 160 --appearance-ok-only --output "D:\SPI\reports\area_40_160_ai_ok"
```

此選項檢查 CSV 的 `ai_rule_checks` 中 `yolo_obb.passed=true`。外觀判 NG 的資料列會排除；若原本外觀 OK、但因體積超限而使 `is_pass=23`，仍會分析其面積。缺少或損壞 AI 外觀記錄時會列入錯誤並排除，不猜測為 OK。保護性 CSV 通常沒有 AI 外觀記錄，使用此選項時會記錄這項缺漏。

輸出的 **OK／NG 是面積條件的判定**，不是整體 AI 最終判定。面積 OK 的影像仍可能體積 NG；面積 NG 也可能原本就因體積 NG，因此不可直接將面積 NG 次數加到整體最終 NG 張數。

### 輸出

輸出目錄必須在輸入資料目錄之外，每次執行覆寫其中同名檔。三份 CSV 都使用 UTF-8 BOM，方便 Excel 開啟：

| 檔案 | 內容 |
|---|---|
| `component_area_summary.csv` | 每個元件一列，含上下限、符合筆數、排除的外觀 NG 數、異常數、有效總數、OK／NG 數、低於／高於門檻數、OK／NG 比例、最小／最大／平均面積及 `scope` |
| `component_area_details.csv` | 每筆有效數據的來源 CSV、資料列號、元件、影像名稱、原始面積數值、新面積判定及原始 `is_pass` |
| `component_area_errors.csv` | 缺少欄位、CSV 損壞、數值空白／非有限數字、AI 外觀記錄缺漏等問題 |

`scope=all` 表示全部符合元件的資料；`scope=appearance_ok` 表示只分析 AI 外觀 OK。`total_count` 只包含有效且符合篩選的資料，等於 `ok_count + ng_count`；`ng_count = low_ng_count + high_ng_count`。`matched_count` 則等於 `total_count + excluded_ai_ng_count + invalid_count`。比例的分母為 `total_count`，無有效資料時留白，不把缺少資料當成 0% NG。

終端機也會直接顯示各元件的總數、OK、NG、上下限 NG、異常及排除數量。數值無效時排除該列；CSV 缺少必要欄位或結構損壞時整份排除並記錄錯誤。有任何錯誤，或任一指定元件沒有有效資料時，exit code 為 1；參數錯誤為 2，完成且有有效資料則為 0。試算不同門檻時，建議分別輸出到 `area_10_160`、`area_40_160` 等目錄，方便比較。

## 日期區間內的模型、面積與體積 OK／NG

在專案根目錄執行，預設使用 config/ai_server.json 的 paths.backup_output_root。可用 --backup 指定另一份備份根目錄。

```bat
judgement_statistics.bat --start-date 2026-11-01 --end-date 2026-11-30
python -m app.tools.judgement_statistics --backup "D:\SPI\backup" --start-date 2026-11-01 --end-date 2026-11-30 --output reports
```

按 YYYY-MM-DD/job_id/ai_result/manifest.json 的資料夾日期篩選，含首尾日。每筆正常 processed CSV 資料列計一次，排除 fallback 並於終端顯示排除筆數。缺少必要稽核欄位或資料與 manifest 不符時停止並提示來源。

輸出 judgement_起日_迄日.csv（UTF-8 BOM），同區間重跑會覆寫。先列合計，再列有資料的各日。模型外觀、面積實判與體積實判取自 ai_rule_checks 的 yolo_obb、area、volume。跳過的項目列為未判定。最終結果取自 is_pass。佔總數以所有正常列為分母，佔已判定只用該項 OK 加 NG，無判定時留白。

全量重算包含外觀 NG 的資料，分別套用備份中的元件規則或舊版 CSV 上下限，含邊界。無規則來源或缺少元件規則快照時列為無資料。同一列可能多項 NG，各項 NG 不可相加當作最終 NG。
