# CaliMed

Patient-conditioned medication recommendation (`rec_main`) and static OCC/DDI
confidence calibration with diagnosis-weighted medication history (`cal_main`).
Includes recommendation/calibration baselines and paper ablations.

## Installation

Use Python 3.10+ with a suitable PyTorch CPU/CUDA build. Run from the repository root:

```bash
pip install -e ".[text,chemistry,dev]"
# Optional DMNC and TraceDR dependencies:
pip install -e ".[dmnc,tracedr]"
```

## External resources

Keep datasets, pretrained weights and generated outputs outside this repository.

| Resource | Source and use |
| --- | --- |
| MIMIC-IV 3.1 | Obtain access through [PhysioNet](https://physionet.org/content/mimiciv/3.1/) and download the hospital tables. Pass the extracted `hosp` directory to `build-dataset --raw`. |
| DrugBank | Obtain exports from [DrugBank](https://go.drugbank.com/releases/latest). Prepare an ordered `drugbank.pkl` list of dictionaries with `drugbank_id`, `name`, and `indication`; a SMILES CSV (`drugbank_id`, `moldb_smiles`); and an ATC CSV (`atc5`, `drugbank_id`). |
| DDI and drug-code mappings | Get `drug-atc.csv`, `ndc2atc_level4.csv` and `ndc2rxnorm_mapping.txt` from [GAMENet/data](https://github.com/sjy1203/GAMENet/tree/master/data). Download `drug-DDI.csv` through the link in its [preprocessing guide](https://github.com/sjy1203/GAMENet#data-preprocessing). |
| Text models and CE fine-tuning | Download [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) and [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3). CE fine-tuning follows [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding/tree/master/examples/finetune/reranker); `train-ce` is CaliMed's compact Transformers-based training entry point. |

The dataset builder also requires external frozen cohort files:
`manifest.json`, `patient_splits.json`, `recommender_splits.json`,
`calibration_split_manifest.json` and `replacement_audit.json`.
The audited mapping CSV must contain `ndc11`, `normalized_name`,
`resolution_status` and `selected_drugbank_ids`. These project-specific inputs
are separate from GAMENet's NDC mappings and processed MIMIC-III data.

## Data and features

Replace `/path/to/...` with your external resource locations. Output directories
must be new. The following examples use Bash and `cuda:0`; use `cpu` when needed.

```bash
calimed_work=/path/to/work
calimed_dataset="$calimed_work/dataset"
calimed_config=configs/main.json

calimed build-resources --drugbank /path/to/drugbank.pkl --smiles /path/to/smiles.csv --ddi /path/to/drug-DDI.csv --drug-atc /path/to/drug-atc.csv --drugbank-atc /path/to/drugbank_atc.csv --output "$calimed_work/resources"
calimed build-dataset --raw /path/to/mimic/hosp --cohort /path/to/cohort --mapping /path/to/pair_mapping_audit.csv --resources "$calimed_work/resources" --config "$calimed_config" --output "$calimed_dataset"
calimed_config="$calimed_dataset/config.json"

calimed encode --dataset "$calimed_dataset" --encoder /path/to/Bio_ClinicalBERT --config "$calimed_config" --output "$calimed_work/embeddings" --device cuda:0
calimed build-ce-data --dataset "$calimed_dataset" --embeddings "$calimed_work/embeddings" --config "$calimed_config" --output "$calimed_work/ce_data"
calimed train-ce --data "$calimed_work/ce_data" --model /path/to/bge-reranker-v2-m3 --output "$calimed_work/ce" --device cuda:0
calimed rank --dataset "$calimed_dataset" --embeddings "$calimed_work/embeddings" --model "$calimed_work/ce/best" --config "$calimed_config" --output "$calimed_work/features" --device cuda:0
calimed prepare --dataset "$calimed_dataset" --features "$calimed_work/features" --config "$calimed_config" --output "$calimed_work/prepared"
```

For an existing canonical frozen dataset, skip construction and set
`calimed_dataset` to its directory and `calimed_config=configs/main.json`.
Rebuilt datasets use their emitted `config.json` throughout.

## Training and evaluation

```bash
calimed train backbone --data "$calimed_work/prepared" --output "$calimed_work/backbone" --device cuda:0
calimed train history --data "$calimed_work/prepared" --checkpoint "$calimed_work/backbone/model.pt" --output "$calimed_work/rec_main" --device cuda:0
calimed train calibrator --data "$calimed_work/prepared" --checkpoint "$calimed_work/rec_main/model.pt" --output "$calimed_work/cal_main" --device cuda:0
calimed predict --data "$calimed_work/prepared" --checkpoint "$calimed_work/cal_main/model.pt" --split test --output "$calimed_work/test.npz" --device cuda:0
calimed evaluate --data "$calimed_work/prepared" --predictions "$calimed_work/test.npz" --split test
pytest -q
```

Recommendation scores CE Top300 candidates on the fixed 888-drug axis.
Calibration preserves the original strict `p > 0.5` recommendation set.
Default fitting/selection uses ordered train5400/600 for recommendation and
ordered dev5400/600 for calibration. Calibration uses `NLL + 0.5 SoftECE`
for training and model selection. Recipes are in `configs/main.json`.

Ablations are listed in `src/calimed/variants.py`. Select one with
`train backbone --variant rec_no_patient` or
`train calibrator --variant cal_no_history`; history inherits the backbone variant.
Use `--paper-ablation` for a main model under its ablation study protocol.

## Baselines

Recommendation: RETAIN, LEAP, DMNC, GAMENet, SafeDrug, DrugDoctor, SMR, TraceDR,
VITA and MoleRec. Calibration: Uncal, TS, VS, ETS, PS, IR, FW, UM, ARC and CaGCN.

```bash
calimed baseline train gamenet --dataset "$calimed_dataset" --config "$calimed_config" --output "$calimed_work/gamenet" --device cuda:0
for split in dev test; do
    calimed baseline predict --dataset "$calimed_dataset" --config "$calimed_config" --checkpoint "$calimed_work/gamenet/model.pt" --split "$split" --output "$calimed_work/gamenet_$split.npz" --device cuda:0
done
calimed baseline fit-calibration ts --dataset "$calimed_dataset" --config "$calimed_config" --predictions "$calimed_work/gamenet_dev.npz" --output "$calimed_work/ts"
calimed baseline calibrate --dataset "$calimed_dataset" --config "$calimed_config" --checkpoint "$calimed_work/ts/model.pkl" --predictions "$calimed_work/gamenet_test.npz" --split test --output "$calimed_work/ts_test.npz"
calimed baseline evaluate --dataset "$calimed_dataset" --config "$calimed_config" --predictions "$calimed_work/ts_test.npz" --split test
```

Use `calimed --help` or `calimed baseline --help` for all commands.
