# Heart Risk Imaging — Deep Learning POC

## 1. Scope

This project is the **image-only Deep Learning component** of the Heart Risk POC.

The model takes an **echocardiogram image** as input and produces:

- A predicted cardiac segmentation mask
- Numerical image-derived features

This component does not directly predict heart-attack risk.

---

## 2. Image Pipeline

```text
Echocardiogram Image
        ↓
      U-Net
        ↓
Predicted Segmentation Mask
        ↓
Image Feature Extraction
        ↓
Numerical Image Features