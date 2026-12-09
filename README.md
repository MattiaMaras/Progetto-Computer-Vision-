# Multi-person 2D pose estimation su MPII

Progetto del corso "Analisi di Immagini e Video (Computer Vision)", Università della Calabria, a.a. 2026/27.

Pipeline a due stadi: Faster R-CNN di torchvision per trovare le persone, poi su ogni persona
una rete di posa a heatmap (ResNet-50 + convoluzioni trasposte).

## Installazione

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

oppure `uv sync`. Su Colab impostare `os.environ["CV_PROJECT_ROOT"]` sulla cartella del progetto
prima di importare `src/config.py`. I dati vanno in `data/` (vedi `data/README.md`).

## File

- `src/config.py`: percorsi, iperparametri, costanti del dataset
- `src/data.py`: annotazioni, split per video, flip
- `src/evaluation.py`: le funzioni del notebook di valutazione
- `src/eda.py`: analisi dei dati
- `src/verify.py`: controlli su split, flip, valutazione e heatmap
- `src/detector.py`: Faster R-CNN COCO con cache delle detection
- `src/baseline0.py`: baseline con la posa media
- `src/pose_data.py`: ritagli, augmentation, heatmap
- `src/model.py`: rete di posa e loss
- `src/train.py`, `src/predict.py`, `src/plot_curves.py`: training, predizioni, curve
- `outputs/esperimenti.csv`: registro degli esperimenti

## Comandi

```bash
python src/verify.py
python src/train.py pose_v1
python src/predict.py val pose_v1_best.pth
python src/predict.py test pose_v1_best.pth
```
