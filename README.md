# NLP Final Project — SciFact

Project for the NLP course final. The idea is to work with scientific claim verification using the [SciFact](https://github.com/allenai/scifact) dataset.

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Download the data

```bash
python scripts/download_data.py
```

This downloads the official SciFact release and extracts it into `data/scifact/`.  
If the files are already there, the script skips the download.

## Project layout

```
data/           # dataset files (not committed if large)
src/            # python code
scripts/        # utility scripts
notebooks/      # experiments / exploration
outputs/        # results, figures, etc.
paper/          # report / paper drafts
```

## Dataset

SciFact contains scientific claims paired with abstracts. Each claim is labeled as SUPPORT, CONTRADICT, or NOINFO with respect to evidence sentences in the abstracts.

More info: https://github.com/allenai/scifact
