# Bangla Sign Language (BdSL) Recognition — Evaluation Report

## 1. Dataset & Feature Summary
- **Total Samples:** 6750
- **Total Sign Classes:** 15
- **Engineered Features:** 68 (2D translation/scale-invariant landmarks, tip distances, tip-PIP/MCP ratios, joint flexion cosines, inter-tip distances, thumb-across-palm ratios)
- **Selected Best Classifier:** `RandomForest`

## 2. Multi-Model Benchmark (5-Fold Stratified CV & 20% Hold-Out Test)
| Model | 5-Fold CV Accuracy | Test Accuracy | Macro F1-Score |
|---|---:|---:|---:|
| RandomForest | 1.0000 | 1.0000 | 1.0000 |
| SVM_RBF | 1.0000 | 1.0000 | 1.0000 |
| MLP_NeuralNet | 0.9993 | 0.9993 | 0.9993 |
| KNN_Distance | 1.0000 | 1.0000 | 1.0000 |

## 3. Per-Class Test Performance (`RandomForest`)
| Class | Bangla Label | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| `0_shunno` | ০ (শূন্য) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `10_valo` | ভালো (Good) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `11_na` | না / বন্ধ (No) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `12_kharap` | খারাপ (Bad) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `13_olpo` | অল্প (Little) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `14_sahajjo` | সাহায্য (Help) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `1_ek` | ১ (এক) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `2_dui` | ২ (দুই) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `3_tin` | ৩ (তিন) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `4_char` | ৪ (চার) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `5_pach` | ৫ (পাঁচ) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `6_chhoy` | ৬ (ছয়) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `7_sat` | ৭ (সাত) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `8_aat` | ৮ (আট) | 1.0000 | 1.0000 | 1.0000 | 90 |
| `9_noy` | ৯ (নয়) | 1.0000 | 1.0000 | 1.0000 | 90 |

## 4. Visual Artifacts
- `results/confusion_matrix.png`
- `results/model_comparison.png`
- `results/feature_importance.png`