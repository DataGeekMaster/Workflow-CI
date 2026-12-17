# Workflow-CI

Workflow CI untuk melatih ulang model klasifikasi Breast Cancer Wisconsin secara otomatis menggunakan MLflow Project dan GitHub Actions.

## Struktur Folder
```text
Workflow-CI/
├── .github/workflows/mlproject-ci.yml
└── MLProject/
    ├── MLProject
    ├── conda.yaml
    ├── modelling.py
    └── dataset_preprocessing/
        ├── train.csv
        └── test.csv
```

## Menjalankan Secara Lokal
```bash
cd MLProject
python modelling.py --max_iter 1000
```
Artefak training tersimpan di `MLProject/mlruns/` dan pada GitHub Actions diunggah sebagai artifact `mlruns-artifacts`.
