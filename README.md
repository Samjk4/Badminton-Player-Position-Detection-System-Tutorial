# Badminton Player Position Detection System

本專案透過 YOLOv9 與自有羽球資料集，實現球員位置偵測與影片檢測流程。
主要流程設計為在 Google Colab 環境中執行，從資料準備、模型訓練、到影片偵測輸出結果。

## 主要功能

- 安裝所需套件
- 連接 Google Drive
- 下載並準備 YOLOv9 程式碼
- 上傳並解壓資料集
- 下載預訓練權重
- 訓練 YOLOv9 模型
- 單張影像與影片的偵測與輸出

## 環境要求

- Google Colab
- Python
- `pillow==10.1.0`

## 使用步驟

### 1. 安裝套件

在 Colab 中執行：

```python
!pip install pillow==10.1.0
```

### 2. 連接 Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 3. 下載 YOLOv9 程式庫

```python
!git clone https://github.com/caijiayou/yolov9_v1.git
```

並將資料夾更名為 `yolov9`：

```python
import os
os.rename('yolov9_v1', 'yolov9')
```

### 4. 安裝 YOLOv9 依賴

```python
%cd yolov9
!pip install -r requirements.txt
%cd
```

### 5. 上傳並準備資料集

將資料集壓縮檔上傳至 Google Drive，例如：

`/content/drive/MyDrive/dataset.zip`

然後執行：

```python
!rm -rf /content/data
!mkdir /content/data
!cp /content/drive/MyDrive/dataset.zip /content/data/dataset.zip
!unzip /content/data/dataset.zip -d /content/data
!rm -rf /content/data/dataset.zip
```

接著將解壓後的資料集移到 YOLOv9 專案目錄：

```python
import shutil
source_dir = '/content/data/dataset'
target_dir = '/content/yolov9/data'
shutil.move(source_dir, target_dir)
```

### 6. 下載預訓練權重

```python
!mkdir /content/yolov9/weight
!wget -O /content/yolov9/weight/yolov9-c.pt https://github.com/WongKinYiu/yolov9/releases/download/v0.1/yolov9-c.pt
```

### 7. 開始訓練模型

```python
%cd /content/yolov9
!python train_dual.py \
--batch 4 --epochs 20 --img 640 --device 0 --min-items 0 --close-mosaic 15 \
--data /content/yolov9/data/datasets.yaml \
--weights /content/yolov9/weight/yolov9-c.pt \
--cfg models/detect/yolov9-c.yaml \
--hyp hyp.scratch-high.yaml
```

> 訓練結果會儲存在 `yolov9/runs/train/exp*/weights/best.pt`。

### 8. 單張影像偵測

```python
%cd /content/yolov9
!python detect_dual.py --weights /content/yolov9/runs/train/exp2/weights/best.pt \
--conf 0.75 \
--source /content/yolov9/data/dataset/images/test/badminton_2.png \
--device 0
```

### 9. 影片偵測

先將影片從 Google Drive 複製到專案資料夾：

```python
import os
import shutil
src = '/content/drive/MyDrive/test.mp4'
dst_dir = '/content/yolov9/data/dataset/videos'
dst = os.path.join(dst_dir, 'test.mp4')
os.makedirs(dst_dir, exist_ok=True)
shutil.copy(src, dst)
print(f'影片已移動到: {dst}')
```

執行偵測：

```python
!python detect_dual.py --weights /content/yolov9/runs/train/exp2/weights/best.pt \
--conf 0.75 \
--source /content/yolov9/data/dataset/videos/test.mp4 \
--device 0
```

### 10. 在 Colab 中觀看結果影片

```python
import glob
from IPython.display import Video
result_video = sorted(glob.glob('runs/detect/exp*/test.mp4'))[-1]
print('結果影片路徑:', result_video)
Video(result_video, embed=True, width=640, height=480)
```

## 注意事項

- 請確保 `datasets.yaml` 以及資料集目錄結構正確。
- 若遇到權重或資料路徑錯誤，請確認路徑是否為 Colab 中的絕對路徑。
- 本專案主要示範在 Google Colab 上進行模型訓練與偵測，若要移轉至本機執行，需手動調整路徑與環境設定。

## 建議

- 若需要更穩定的訓練，可調整 `batch`、`epochs`、`img` 與 `--hyp` 參數。
- 若要辨識更多種類，可修改 `datasets.yaml` 的 `names` 與標註資料。
