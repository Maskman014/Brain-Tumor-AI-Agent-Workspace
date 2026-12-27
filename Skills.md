---
name: brain-tumor-mri-screening
description: Screens brain MRI scans for tumors using a ResNet-18 model, with Grad-CAM heatmaps and printable reports. Use when a user wants to analyse an MRI image, review scan history, or export results.
---

# Brain Tumor MRI Screening

## When to use
Use this skill when the user uploads a brain MRI image (JPG or PNG) and asks whether it shows a tumor, or wants past scan results, a CSV export, or a printable report.

## Steps
1. Ask the user to sign up or log in to the app at http://127.0.0.1:5000.
2. Upload the MRI image on the Analyze page. Add a patient identifier if available.
3. Read the result: the predicted class, confidence, and the Grad-CAM heatmap showing where the model looked.
4. If confidence is below 75%, flag the result as inconclusive.
5. Use the History page to search, or export all results as CSV.
6. Open a scan's report to print it.

## Limits
- This is an educational tool, not a medical device.
- Always state that only a doctor can diagnose a tumor.
- A normal result is not a clearance.
