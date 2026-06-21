# 🩸 Blood Cell Detector

A YOLO-based deep learning model for detecting and classifying blood cells from microscopic images.

## Features

- Detects Red Blood Cells (RBC)
- Detects White Blood Cells (WBC)
- Detects Platelets
- WBC counting and visualization
- Model evaluation with confusion matrix
- Easy training and inference pipeline

---

## Project Structure

```text
Blood-Cell-Detector/
│
├── BCCD/
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
│
├── Model/
│   └── best_model.pt
│
├── Results/
│   ├── prediction_result.png
│   ├── wbc_detection.png
│   ├── confusion_matrix.png
│   └── validation_batch_result.jpg
│
├── train.py
├── testing.py
├── requirements.txt
└── README.md
```

---

## Dataset

The model is trained on the **BCCD (Blood Cell Count and Detection)** dataset.

### Classes

| Class | Description |
|---------|------------|
| RBC | Red Blood Cell |
| WBC | White Blood Cell |
| Platelets | Platelet |

---

## Installation

```bash
git clone https://github.com/yourusername/Blood-Cell-Detector.git
cd Blood-Cell-Detector

pip install -r requirements.txt
```

---

## Training

```bash
python train.py
```

Training outputs are saved in:

```text
runs/detect/yolo11_bccd
```

---

## Inference

```bash
python testing.py
```

The script performs:

- Blood cell detection
- WBC extraction
- WBC counting
- Result visualization

---

## Results

### Sample Detection

![Prediction Result](Results/prediction_result.jpg)

### WBC Detection

![WBC Detection](Results/wbc_detection.jpg)

### Confusion Matrix

![Confusion Matrix](Results/confusion_matrix.png)

### Training Metrics

![Training Results](Results/validation_batch_result.jpg)


## Technologies Used

- Python
- Ultralytics YOLO
- OpenCV
- NumPy
- Matplotlib
- PyTorch

---

## License

This project is intended for educational and research purposes.

## Contact

For questions, collaborations, or project inquiries:

- Email: kamranzulfiqar101@gmail.com