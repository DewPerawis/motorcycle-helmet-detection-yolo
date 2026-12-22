# Motorcycle Helmet Detection with YOLOv8

Fine-tuning YOLOv8 to tell whether motorcycle riders are wearing helmets. The project covers annotation conversion, five training experiments, automatic hyperparameter tuning, and a Gradio demo for images, video, and webcam.

| Class | Meaning |
|---|---|
| `helmet` | Rider wearing a helmet |
| `head` | Rider without a helmet |

The best model, **YOLOv8m with modified training settings**, reached **0.8667 mAP@0.5** on the validation split. Automatic tuning did not beat it.

## Results

All scores come from the validation split, at the epoch with the highest mAP@0.5.

| Experiment | Model | Optimizer | lr0 | Batch | Best epoch | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Final-epoch mAP@0.5 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | YOLOv8n | SGD* | 0.01* | 8 | 23 / 50 | 0.8533 | 0.4969 | 0.7671 | 0.8253 | 0.7952 | 0.8164 |
| `modified_nano` | YOLOv8n | AdamW | 0.001 | 16 | 63 / 100 | 0.8570 | 0.4908 | 0.7899 | 0.8381 | 0.8133 | 0.8272 |
| `modified_small` | YOLOv8s | AdamW | 0.001 | 16 | 39 / 100 | 0.8624 | 0.5023 | 0.8185 | 0.7861 | 0.8019 | 0.8024 |
| **`modified_medium`** | **YOLOv8m** | **AdamW** | **0.001** | **8** | **40 / 100** | **0.8667** | **0.4920** | **0.7836** | **0.8196** | **0.8012** | **0.8022** |
| `tuned_medium` | YOLOv8m | AdamW | 0.0005 | 8 | 15 / 100 | 0.8414 | 0.4985 | 0.7705 | 0.8122 | 0.7908 | 0.7512 |

\* As written in the experiment log. `train.py` leaves the optimizer on Ultralytics' `auto` setting, which picks AdamW with a learning rate near 0.0017 for a run this short. The training log agrees: its learning rate peaks at 0.0016. The baseline was therefore most likely trained with AdamW, not SGD.

![Comparison table of the five experiments](report/01_comparison_table.png)

![mAP of the five experiments](report/02_map_barchart.png)

![Validation mAP and training loss by epoch](report/03_learning_curves.png)

![Precision, recall, and F1](report/04_precision_recall_f1.png)

## Key findings

- **Small, steady gains in mAP@0.5.** The score rose from 0.8533 (baseline) to 0.8570 (nano), 0.8624 (small), and 0.8667 (medium). The modified runs used a cosine learning rate, MixUp, CopyPaste, rotation, and 100 epochs instead of 50. Several settings changed together, so the gain cannot be credited to one of them.
- **Tuning did not help.** A 25-trial evolutionary search with 15 epochs per trial was followed by a 100-epoch run. That run peaked at epoch 15 with 0.8414 and ended at 0.7512, below the untuned YOLOv8m. One likely reason is that settings chosen for short trials do not suit long training. The tuned run also had almost no MixUp, CopyPaste, or rotation, and it overfitted early.
- **Stricter overlap shows no clear winner.** The mAP@0.5:0.95 values all fall between 0.4908 and 0.5023. They are read at the best mAP@0.5 epoch, not at each run's own best epoch for that metric, so small differences should not be used to rank the models.

## Limitations

- **There is no test set.** The data has one 80/20 train/validation split (`seed=42`): 611 training and 153 validation images. The validation split was also used to pick the best epoch and compare models, so the scores are likely optimistic for new images.
- **Each experiment ran once** on a small validation set. Differences of about 0.01 may be noise.
- **The demo is a local prototype.** It has not been tested as a road safety or enforcement system.

## Pipeline

```mermaid
flowchart LR
    A[Pascal VOC XML] --> B[convert_voc_to_yolo.py]
    B --> C[split_dataset.py<br/>80/20, seed 42]
    C --> D[5 YOLOv8 experiments]
    D --> E[generate_report.py]
    D --> F[Gradio demo]
```

## Quickstart

### Check the saved results (no GPU)

```bash
python scripts/verify_results.py
pip install scikit-learn
python -m unittest discover -s tests -v
```

### Train

The dataset and trained weights are not included. The data matches the public [Helmet Detection](https://www.kaggle.com/datasets/andrewmvd/helmet-detection) dataset on Kaggle: 764 images with Pascal VOC boxes. Put the images in `dataset/images/` and their Pascal VOC files in `dataset/annotations/`. The XML class names are `With Helmet` and `Without Helmet`.

```bash
pip install -r requirements.txt
python convert_voc_to_yolo.py
python split_dataset.py
python train.py               # baseline
python train_experiments.py   # nano, small, and medium
python tune_best_model.py     # tuning and final training
python generate_report.py     # charts
```

The scripts skip experiments that are already in `experiment_log.json`, and skip tuning if `best_hyperparams.json` exists. Move those files away first to train from scratch.

### Run the demo

The demo looks for weights in `runs/detect/`. To use another file, pass `--model` or set `MODEL_PATH`:

```bash
python demo.py --model path/to/best.pt
```

Open <http://localhost:7860>. The Video tab needs [FFmpeg](https://ffmpeg.org/) to play videos in the browser.

## Project structure

```
convert_voc_to_yolo.py, split_dataset.py   Data preparation
train.py, train_experiments.py             Baseline and modified runs
train_modified_local.py, _kaggle.py        Single-run versions
tune_best_model.py                         Tuning and final training
recover_nano.py, recover_tune.py           Rebuild logs after an interrupted run
generate_report.py                         Charts
predict.py, demo.py                        Command-line prediction and Gradio demo
experiment_log.json, experiment_results.csv, best_hyperparams.json
report/                                    Charts used above
scripts/verify_results.py                  Checks the saved results
tests/                                     Unit tests
```

## My role and contribution

**Perawis Buranasing (Dew)** implemented the project end to end: annotation conversion, the data split, all five training runs, hyperparameter tuning, the charts, and the Gradio demo.

## Academic context

Course project for ITCS351 Introduction to Computer Vision (Track B: model fine-tuning and modification), Faculty of ICT, Mahidol University.
