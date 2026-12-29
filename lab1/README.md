# Lab 01: Image Segmentation (Thresholding)

## Activate Virtual Environment (PowerShell)

```powershell
cd y:\computer-vision-lab-4-2\lab1
.\venv\Scripts\Activate.ps1
```

## Homework: Adaptive Thresholding using Local Statistics

Run on a single image or an entire folder:

```powershell
python homework/adaptive_local_statistics.py --image input/fruit.jpeg --no-show
python homework/adaptive_local_statistics.py --image input --no-show
```

Optional flags: `-k <odd_window_size>`, `--a <std_weight>`, `--b <mean_weight>`, `--figure-caption "<text>"`.

## Lab Task Scripts

```powershell
python lab_tasks/iterative_global_thresholding.py --image input/fruit.jpeg --no-show
python lab_tasks/otsu_thresholding.py --image input/fruit.jpeg --no-show
python lab_tasks/adaptive_moving_average.py --image input/fruit.jpeg --no-show
```
