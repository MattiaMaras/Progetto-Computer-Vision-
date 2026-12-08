# Multi-person 2D pose estimation su MPII

Progetto del corso "Analisi di Immagini e Video (Computer Vision)", Università della Calabria, a.a. 2026/27.

Pipeline a due stadi: un detector di persone (Faster R-CNN, torchvision) e, su ogni persona,
una rete di posa a heatmap (ResNet-50 + convoluzioni trasposte).

## Installazione

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Su Colab: imposta `os.environ["CV_PROJECT_ROOT"]` sulla cartella del progetto in Drive prima di importare `src/config.py`.
I dati vanno in `data/` (vedi `data/README.md`).

## Struttura

```
src/
├── config.py      # percorsi, costanti del dataset, iperparametri, device
├── data.py        # caricamento, conversione 0-based, split per video, flip, Dataset
├── evaluation.py  # copia fedele del notebook di valutazione (Recall@0.5, PCKh@0.1)
├── eda.py         # analisi esplorativa -> outputs/eda_stats.json e outputs/figure/
└── verify.py      # verifiche: split, flip, Dataset, valutazione identica al notebook
notebooks/         # training, test, analisi qualitativa
outputs/           # registro degli esperimenti e figure
```

## Verifiche

```bash
python src/eda.py
python src/verify.py
```
