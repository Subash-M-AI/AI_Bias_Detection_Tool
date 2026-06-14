# AI Ethics & Bias Detection Platform 🛡️

A professional NLP-powered platform for detecting and mitigating bias, toxicity, and unethical content in text.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.9+
- Node.js 18+
- MongoDB (Local or Atlas)

### 2. Backend Setup
```bash
cd backend
pip install -r requirements.txt
python main.py
```

### 3. ML Model Training (Optional, pre-trained provided)
```bash
cd training
python train_bias_model.py
```

### 4. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

## 🛠️ Features
- **Bias Detection**: Identifies gender, racial, and religious bias using a custom ML classifier.
- **Toxicity Scoring**: Real-time analysis of harmful content using BERT models.
- **Explainable AI (XAI)**: Highlights biased words and provides explanations.
- **Ethical Rewrite**: Suggests neutral alternatives for biased phrases.
- **History Tracking**: Saves all analyses to MongoDB for audit and review.

## 🐳 Docker Deployment
```bash
docker build -t ai-bias-detector .
docker run -p 8000:8000 ai-bias-detector
```

## 🧠 Technology Stack
- **Backend**: FastAPI
- **Frontend**: React (Vite)
- **ML**: HuggingFace Transformers, Scikit-learn
- **Database**: MongoDB
- **Styling**: Premium CSS (Glassmorphism & Dark Mode)
