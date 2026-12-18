# Pneumonia_Detection
# How Accurately Can Vision Language Models Detect Pneumonia from Chest X-rays?

Compares two vision-language models, run locally with [Ollama](https://ollama.com), on telling **pneumonia** from **normal** pediatric chest X-rays with no extra training (zero-shot). The models are MedGemma:4b, which is medical-tuned, and Gemma4:4b, which is general-purpose.

Research paper: [link to PDF]. Mentored by Md Masudur Rahman (Purdue University).

## Results
200 images (100 pneumonia, 100 normal), same images for both models.

| Model | Accuracy | Precision | Recall / Sensitivity | Specificity | F1 | NPV | Balanced acc. |
|---|---|---|---|---|---|---|---|
| MedGemma:4b | 57.5% | 0.941 | 0.160 | 0.990 | 0.274 | 0.541 | 0.575 |
| Gemma4:4b | **65.5%** | 0.861 | **0.370** | 0.940 | **0.518** | 0.599 | 0.655 |

**Confusion matrices**

| | Gemma4:4b: predicted PNEUMONIA | Gemma4:4b: predicted NORMAL | MedGemma:4b: predicted PNEUMONIA | MedGemma:4b: predicted NORMAL |
|---|---|---|---|---|
| **Actual PNEUMONIA** | 37 | 63 | 16 | 84 |
| **Actual NORMAL** | 6 | 94 | 1 | 99 |

**Key finding:** neither model is reliable at finding pneumonia. Both missed most pneumonia cases (recall under 40%). The medical-tuned MedGemma was the most cautious: 99% specificity, but it caught only 16 of 100 pneumonia images. The general Gemma4 scored higher overall (65.5% vs 57.5%) because it flagged more pneumonia cases. One accuracy number hides these trade-offs.

## Method
1. Randomly sample a balanced set of images (default 100 pneumonia, 100 normal) with a fixed seed (42), so runs can be repeated.
2. Send each image to the model with a forced-choice prompt: answer only `PNEUMONIA` or `NORMAL`.
3. Parse the answer and count invalid responses and errors separately.
4. Compute a confusion matrix plus accuracy, precision, recall/sensitivity, specificity, F1, NPV and balanced accuracy.
5. Save per-image predictions and metrics to CSV.

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), Kermany et al. Download it and put the class folders next to the script:
```
PNEUMONIA/
NORMAL/
benchmark.py
```
The images are not included in this repo.

## How to run
```bash
pip install ollama
ollama pull gemma4   # or medgemma
python benchmark.py
```
Change `model_name`, `num_pneumonia` and `num_normal` at the top of the script.

## Outputs
- `pneumonia_predictions.csv`: one row per image, with the true label, the prediction and the raw model response
- `pneumonia_metrics.csv`: all metrics and settings

## Limitations and next steps
- 200 pediatric images from one dataset, so results may not hold for adult X-rays
- Dataset labels are not full clinical diagnoses; this is not a diagnostic tool
- Add confidence scores and measure calibration (Expected Calibration Error, Brier score)
- Test more models (LLaVA-Med, CheXagent) and more datasets (NIH ChestX-ray14, RSNA Pneumonia)
- Compare against a small CNN trained on the same dataset
- Try different prompts (e.g. asking for reasoning first) to see how much wording changes accuracy

*For research and learning only. Not medical advice.*
