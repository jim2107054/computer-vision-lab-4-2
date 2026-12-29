# Lab 01: Image Segmentation (Thresholding)

CSE 4218: Computer Vision Laboratory — Lab 01 implementation and homework.

## Folder Structure

```text
lab1/
├── Lab 01 + Image Segmentation (Thresholding).pdf
├── venv/                                # Python virtual environment
├── requirements.txt                     # Python dependencies
├── input/                               # Put your input images here
├── output/                              # Saved binary images and visualizations
├── lab_tasks/
│   ├── iterative_global_thresholding.py # Slides 2–5
│   ├── otsu_thresholding.py             # Slides 6–9
│   └── adaptive_moving_average.py       # Slides 12–15
└── homework/
    └── adaptive_local_statistics.py     # Slide 11 Homework
```

## Setup & Activation (PowerShell)

```powershell
cd y:\computer-vision-lab-4-2\lab1
.\venv\Scripts\Activate.ps1
```

## Running the Homework (Adaptive Thresholding using Local Statistics)

Place your input image in `lab1/input/` (for example `input/sample.png`), then run:

```powershell
# Default linear threshold mode: T(x,y) = a * sigma(x,y) + b * m(x,y)
python homework/adaptive_local_statistics.py --image input/sample.png -k 15 --a 0.5 --b 0.9

# Gonzalez & Woods predicate mode: f(x,y) > a * sigma(x,y) AND f(x,y) > b * m(x,y)
python homework/adaptive_local_statistics.py --image input/sample.png -k 15 --a 30 --b 1.5 --mode predicate

# Using global mean m_G instead of local mean m_xy
python homework/adaptive_local_statistics.py --image input/sample.png -k 15 --a 1.0 --b 1.0 --use-global-mean
```

> **Tip for tuning parameters (`-k`, `--a`, `--b`):**
> - For **dark text on a light/unevenly-lit document**, try negative or small `--a` (e.g., `-k 15 --a -0.2 --b 0.95` or `-k 25 --a 0.2 --b 0.9`).
> - For **bright objects on a dark/noisy background**, try positive `--a` (e.g., `-k 15 --a 1.0 --b 1.0` or `--mode predicate`).

## Running the Lab Tasks

```powershell
# Iterative Global Thresholding (Slides 2–5)
python lab_tasks/iterative_global_thresholding.py --image input/sample.png

# Otsu's Thresholding (Slides 6–9)
python lab_tasks/otsu_thresholding.py --image input/sample.png

# Adaptive Thresholding using Moving Average (Slides 12–15)
python lab_tasks/adaptive_moving_average.py --image input/sample.png --n 20 --b 0.95
```

Add `--no-show` to any command to save outputs directly to `lab1/output/` without opening a plot window.
