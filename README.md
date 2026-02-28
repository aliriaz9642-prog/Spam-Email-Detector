# 🛡️ SpamShield AI - Neural Content Guard

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

**SpamShield AI** is a state-of-the-art intelligent email classification system. It combines a robust Machine Learning backend with a stunning, high-performance interactive web interface to provide real-time spam detection.

---

## ✨ Key Features

### 🧠 Intelligent Backend
- **Advanced NLP**: Implements TF-IDF vectorization and Logistic Regression for highly accurate text classification.
- **Robust Pipeline**: Handles varied text inputs, including plain email addresses and complex message bodies.
- **FastAPI Core**: High-performance asynchronous API for lightning-fast inference.

### 🎨 Premium User Interface
- **Glassmorphism Design**: A sleek, modern aesthetic with translucent components and deep blur effects.
- **Interactive Particle System**: A neural-network-themed background that responds dynamically to cursor movement.
- **3D Animated Title**: A high-impact, glowing 3D title with interactive tilt effects.
- **Micro-Animations**: Smooth transitions, scale-up hovers, and animated confidence meters for an elite UX.
- **Dark/Light Mode**: Fully responsive theme engine with instant switching.

---

## 🛠️ Technology Stack

- **Machine Learning**: `Scikit-learn`, `Pandas`, `NumPy`
- **Backend API**: `FastAPI`, `Uvicorn`
- **Frontend**: `HTML5`, `Modern CSS3` (Vanilla), `JavaScript` (ES6+)
- **Templating**: `Jinja2`

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/SpamShield-AI.git
cd SpamShield-AI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup Toy Data (Optional)
If you want to train the model immediately on sample data:
```bash
python setup_toy_data.py
python run_training.py
```

### 4. Launch the Application
```bash
uvicorn api.app:app --reload
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## 📁 Project Structure

```text
SpamShield-AI/
├── api/                # FastAPI application & UI templates
├── data/               # Raw and processed datasets
├── models/             # Trained model serializations (.pkl)
├── src/                # Core ML logic (preprocessing, training)
├── config.yaml         # Project configuration
└── requirements.txt    # Dependency list
```

---

## 📄 License
This project is open-source and available under the MIT License.

---
*Created with ❤️ by Ali Riaz*
