# Release status

This is a staging package, not a validated software release. Merge into the existing repository; retain its dataset, model and LICENSE directories/files.

- Original source files retained; caches removed.
- Python syntax and notebook JSON checked, not runtime execution.
- Missing: final checkpoint files, exact environment export, prepared datasets and verified inference examples.
- Confirm manuscript figure reuse permission and author-approved citation before publication.
- Server paths remain in original research code; counts below include notebook outputs and comments.

## Source inventory

| File | Server path occurrences |
|---|---:|
| `src/build_features_esm2_token_embedding_nt450_ribotricer_openprot.py` | 4 |
| `src/build_features_rnafm_token_nt450_ribotricer_openprot_transcript_5to3_v2.py` | 3 |
| `src/module1/0_src_module1_train.ipynb` | 25 |
| `src/module1/build_features_esm2_token_embedding_nt450_ribotricer_openprot.py` | 4 |
| `src/module1/build_features_rnafm_token_nt450_ribotricer_openprot_transcript_5to3_v2.py` | 3 |
| `src/module1/predict_translation_v3_20260602_step3_baseline.ipynb` | 526 |
| `src/module1/predict_translation_v3_2_20260602.ipynb` | 7038 |
| `src/module1/src_esm2_rnafm_cross_attention_v3/build_model_esm2_rnafm_cross_attention.py` | 0 |
| `src/module1/src_esm2_rnafm_cross_attention_v3/prepare_dataset_esm2_rnafm_cross_attention_MSpp.py` | 4 |
| `src/module1/src_esm2_rnafm_cross_attention_v3/train_esm2_rnafm_cross_attention.py` | 2 |
| `src/module1/stage1_rnafm_trans_position_v1_roc/build_model_rnafm_self_attention_enhanced_position.py` | 0 |
| `src/module1/stage1_rnafm_trans_position_v1_roc/run_10runs_enhanced_position.py` | 0 |
| `src/module1/stage1_rnafm_trans_position_v1_roc/train_rnafm_self_attention_enhanced_position.py` | 0 |
| `src/module2/0_src_module2_train.ipynb` | 19 |
| `src/module2/build_translation_len_matched_10runs_v2.py` | 0 |
| `src/module2/predict_translation_v3_2_stage2_v2.ipynb` | 1323 |
| `src/module2/stage2_rnaesm_cnn_tuning_v1/run_stage2_rnaesm_cnn_tuning_v1.py` | 0 |
| `src/module2/stage2_rnaesm_cnn_tuning_v1/stage2_ep_fmjcpub_external_v1/predict_fmjcpub_enhanced_position_10runs.py` | 0 |
| `src/module2/stage2_rnaesm_cnn_tuning_v1/train_stage2_rnaesm_cnn_tuned_v1.py` | 0 |
| `src/preprocess/predict_translation_v3_20260602_step3_baseline.ipynb` | 526 |
| `src/preprocess/predict_translation_v3_2_20260602.ipynb` | 7038 |
| `src/preprocess/predict_translation_v3_2_stage2_v2.ipynb` | 1323 |
| `src/preprocess/predict_translation_v4_20260622.ipynb` | 85 |

## Static check

All Python files parse and all notebook JSON files load.
