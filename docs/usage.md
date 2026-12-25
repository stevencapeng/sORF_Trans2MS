# Research workflow

Run from the repository root. The following commands use existing argument names; they have not been executed end-to-end.

## Environment
Create a Python 3.10 environment, install the appropriate PyTorch build for your CUDA version, then `pip install -r requirements.txt`. Install [RNA-FM](https://github.com/ml4bio/RNA-FM) following its instructions. The dependency list is provisional.

## RNA token extraction
```bash
python src/build_features_rnafm_token_nt450_ribotricer_openprot_transcript_5to3_v2.py \
  --input_table examples/synthetic_input.csv \
  --out_dir results/rnafm \
  --local_model_dir /path/to/rnafm --device cuda
```

## Protein token extraction
```bash
python src/build_features_esm2_token_embedding_nt450_ribotricer_openprot.py \
  --DATA_PATH examples/synthetic_input.csv --SAVE_DIR results/esm2
```
Check the ESM-2 model loading path inside the script before running. The synthetic input illustrates column names, not a validated benchmark.

## Training and evaluation
- [Module I training instructions](../src/module1/stage1_rnafm_trans_position_v1_roc/README.md)
- [Module II training instructions](../src/module2/stage2_rnaesm_cnn_tuning_v1/README.md)
- [Module II external evaluation](../src/module2/stage2_rnaesm_cnn_tuning_v1/stage2_ep_fmjcpub_external_v1/README_CN.md)

Module II includes an existing ten-checkpoint external evaluation script. It expects a prepared feature table and labels; it is not a general raw-sequence prediction interface. Use only trusted checkpoint and pickle files. Original notebooks retain server paths and require adaptation.
