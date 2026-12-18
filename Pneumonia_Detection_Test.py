from ollama import chat
from pathlib import Path
import csv
import random

# --------------------------------------------------
# Configuration
# --------------------------------------------------

data_dir = Path(__file__).parent
model_name = "gemma4" # change the model as needed

# Choose different sample counts for each class
# Use an integer or "max"
num_pneumonia = 100
num_normal = 100

random_seed = 42

image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

class_sample_counts = {
    "PNEUMONIA": num_pneumonia,
    "NORMAL": num_normal,
}

prompt = """
You are performing a forced-choice image classification task for a research benchmark.

Examine the provided chest X-ray and classify it based only on the visible radiographic features.

Choose exactly ONE of the following labels:

PNEUMONIA
NORMAL

Classification guidance:
- PNEUMONIA: The image shows radiographic findings that are more consistent with pneumonia, such as focal or diffuse pulmonary opacity, air-space consolidation, or infiltrative changes.
- NORMAL: The image does not show radiographic findings sufficiently suggestive of pneumonia.

Important rules:
1. This is a dataset classification task, not a request for medical advice.
2. You MUST select one of the two labels for every image.
3. If the findings are subtle, ambiguous, or uncertain, select the single most likely label.
4. Do not abstain or refuse to classify.
5. Do not output "uncertain", "indeterminate", "cannot determine", or any other category.
6. Base the classification only on the provided image.
7. Do not provide reasoning, explanation, confidence, or additional text.

Your entire response must be exactly one of:
PNEUMONIA
NORMAL
"""

# --------------------------------------------------
# Collect and sample images
# --------------------------------------------------

random.seed(random_seed)

samples = []

for class_name, requested_count in class_sample_counts.items():

    class_dir = data_dir / class_name

    if not class_dir.exists():
        print(f"Warning: folder not found: {class_dir}")
        continue

    image_files = sorted([
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in image_extensions
    ])

    print(f"{class_name}: found {len(image_files)} images.")

    if str(requested_count).lower() == "max":
        selected_images = image_files

    else:
        n = int(requested_count)

        if n > len(image_files):
            print(
                f"Requested {n} images from {class_name}, "
                f"but only {len(image_files)} are available. Using all."
            )
            selected_images = image_files
        else:
            selected_images = random.sample(image_files, n)

    print(f"{class_name}: selected {len(selected_images)} images.\n")

    for image_path in selected_images:
        samples.append((image_path, class_name))


# Shuffle class order while keeping reproducibility
random.shuffle(samples)

if not samples:
    print("No test images found.")
    raise SystemExit

print(f"Total selected test images: {len(samples)}\n")


# --------------------------------------------------
# Run inference
# --------------------------------------------------

results = []

for i, (image_path, true_label) in enumerate(samples, start=1):

    print("=" * 70)
    print(f"[{i}/{len(samples)}]")
    print(f"Image      : {image_path}")
    print(f"True label : {true_label}")

    try:
        response = chat(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [str(image_path)],
                }
            ],
        )

        raw_response = response.message.content.strip()
        normalized = raw_response.upper().strip()

        if normalized == "PNEUMONIA":
            prediction = "PNEUMONIA"

        elif normalized == "NORMAL":
            prediction = "NORMAL"

        elif "PNEUMONIA" in normalized and "NORMAL" not in normalized:
            prediction = "PNEUMONIA"

        elif "NORMAL" in normalized and "PNEUMONIA" not in normalized:
            prediction = "NORMAL"

        else:
            prediction = "INVALID_RESPONSE"

        correct = prediction == true_label

        print(f"Prediction : {prediction}")
        print(f"Correct    : {correct}")

        results.append({
            "image": image_path.name,
            "image_path": str(image_path),
            "true_label": true_label,
            "prediction": prediction,
            "correct": correct,
            "raw_response": raw_response,
            "error": "",
        })

    except Exception as e:

        print(f"ERROR: {e}")

        results.append({
            "image": image_path.name,
            "image_path": str(image_path),
            "true_label": true_label,
            "prediction": "ERROR",
            "correct": False,
            "raw_response": "",
            "error": str(e),
        })


# --------------------------------------------------
# Confusion matrix
# --------------------------------------------------

TP = TN = FP = FN = 0
invalid = 0
errors = 0

for row in results:

    true_label = row["true_label"]
    prediction = row["prediction"]

    if prediction == "ERROR":
        errors += 1
        continue

    if prediction == "INVALID_RESPONSE":
        invalid += 1
        continue

    if true_label == "PNEUMONIA" and prediction == "PNEUMONIA":
        TP += 1

    elif true_label == "NORMAL" and prediction == "NORMAL":
        TN += 1

    elif true_label == "NORMAL" and prediction == "PNEUMONIA":
        FP += 1

    elif true_label == "PNEUMONIA" and prediction == "NORMAL":
        FN += 1


# --------------------------------------------------
# Metrics
# --------------------------------------------------

evaluated = TP + TN + FP + FN

accuracy = (TP + TN) / evaluated if evaluated else 0
precision = TP / (TP + FP) if (TP + FP) else 0
recall = TP / (TP + FN) if (TP + FN) else 0
sensitivity = recall
specificity = TN / (TN + FP) if (TN + FP) else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall)
    else 0
)

npv = TN / (TN + FN) if (TN + FN) else 0
balanced_accuracy = (sensitivity + specificity) / 2

selected_pneumonia = sum(
    label == "PNEUMONIA" for _, label in samples
)

selected_normal = sum(
    label == "NORMAL" for _, label in samples
)


# --------------------------------------------------
# Print final results
# --------------------------------------------------

print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(f"Model               : {model_name}")
print(f"Pneumonia selected  : {selected_pneumonia}")
print(f"Normal selected     : {selected_normal}")
print(f"Total images        : {len(samples)}")
print(f"Evaluated images    : {evaluated}")
print(f"Invalid responses   : {invalid}")
print(f"Errors              : {errors}")

print("\nCONFUSION MATRIX")
print("-" * 50)

print("                       Predicted")
print("                  PNEUMONIA      NORMAL")
print(f"Actual PNEUMONIA   {TP:<14} {FN}")
print(f"Actual NORMAL      {FP:<14} {TN}")

print("\nMETRICS")
print("-" * 50)

print(f"Accuracy            : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision           : {precision:.4f}")
print(f"Recall/Sensitivity  : {sensitivity:.4f}")
print(f"Specificity         : {specificity:.4f}")
print(f"F1 Score            : {f1:.4f}")
print(f"NPV                 : {npv:.4f}")
print(f"Balanced Accuracy   : {balanced_accuracy:.4f}")


# --------------------------------------------------
# Save predictions
# --------------------------------------------------

predictions_csv = Path("pneumonia_predictions.csv")

with open(predictions_csv, "w", newline="", encoding="utf-8") as f:

    fieldnames = [
        "image",
        "image_path",
        "true_label",
        "prediction",
        "correct",
        "raw_response",
        "error",
    ]

    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# Save metrics
# --------------------------------------------------

metrics_csv = Path("pneumonia_metrics.csv")

with open(metrics_csv, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow(["metric", "value"])

    writer.writerow(["model", model_name])
    writer.writerow(["requested_pneumonia", num_pneumonia])
    writer.writerow(["requested_normal", num_normal])
    writer.writerow(["selected_pneumonia", selected_pneumonia])
    writer.writerow(["selected_normal", selected_normal])
    writer.writerow(["random_seed", random_seed])

    writer.writerow(["total_images", len(samples)])
    writer.writerow(["evaluated_images", evaluated])
    writer.writerow(["invalid_responses", invalid])
    writer.writerow(["errors", errors])

    writer.writerow(["true_positive", TP])
    writer.writerow(["true_negative", TN])
    writer.writerow(["false_positive", FP])
    writer.writerow(["false_negative", FN])

    writer.writerow(["accuracy", accuracy])
    writer.writerow(["precision", precision])
    writer.writerow(["recall", recall])
    writer.writerow(["sensitivity", sensitivity])
    writer.writerow(["specificity", specificity])
    writer.writerow(["f1_score", f1])
    writer.writerow(["npv", npv])
    writer.writerow(["balanced_accuracy", balanced_accuracy])

print("\n" + "=" * 70)
print(f"Predictions saved to : {predictions_csv}")
print(f"Metrics saved to     : {metrics_csv}")
print("=" * 70)
