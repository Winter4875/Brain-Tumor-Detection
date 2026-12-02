# Brain Tumor Detection System

An AI-powered Brain Tumor Detection System that analyzes MRI brain images using a deep learning model. The application is developed using Python, Flask, MobileNetV2, and ONNX Runtime.

## Project Overview

This project uses deep learning to classify brain MRI images into four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

Users can register, log in, upload MRI images, view prediction results, and track their prediction history through a web-based dashboard.

## Technologies Used

- **Python 3.11**
- **Flask** – Web application framework
- **TensorFlow / Keras** – Model training
- **MobileNetV2** – Deep learning architecture
- **ONNX Runtime** – Model inference
- **OpenCV and Pillow** – Image processing
- **SQLite** – Database
- **HTML, CSS, JavaScript** – Frontend
- **Chart.js** – Dashboard visualization

## Model Performance

The MobileNetV2 model achieved approximately **84.56% test accuracy** on the test dataset used during development.

The model classifies MRI images into four categories. Performance on new images may vary.

## Project Structure

```text
Brain-Tumor-Detection/
│
├── models/
│   └── brain_tumor_model.onnx
│
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── history.html
│   └── result.html
│
├── static/
│   └── css/
│       └── style.css
│
├── uploads/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Winter4875/Brain-Tumor-Detection.git
```

### 2. Open the project folder

```bash
cd Brain-Tumor-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

### 7. Open in your browser

```text
http://127.0.0.1:5000
```

Register an account, log in, and upload a brain MRI image to test the application.

## Main Features

- User registration and login
- MRI image upload
- Deep learning-based brain tumor classification
- Prediction confidence display
- User-specific prediction history
- Interactive dashboard
- Prediction statistics visualization
- ONNX-based model inference

## Dataset

The project uses the Brain Tumor MRI Dataset by Masoud Nickparvar, available on Kaggle.

## Future Improvements

- Improve model accuracy and generalization.
- Add more MRI image datasets.
- Improve prediction visualization.
- Deploy the application online.
- Add more detailed model evaluation.

## Disclaimer

This project is developed for educational and academic purposes only. It is not a medical diagnostic tool and must not be used to make clinical decisions. Always consult qualified medical professionals for diagnosis and treatment.

## Author

**GitHub:** [Winter4875](https://github.com/Winter4875)

**Project:** Brain Tumor Detection System