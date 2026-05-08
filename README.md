# Diabetes Prediction System

A machine learning-powered healthcare analytics application that predicts diabetes disease using patient health data. The system combines advanced classification models with an interactive web interface and cloud database integration.

## 🎯 Project Overview

This project implements an end-to-end machine learning pipeline for diabetes prediction:
- **Data Processing**: Clean and preprocess patient health datasets
- **Model Training**: Train multiple ML classifiers with cross-validation
- **Web Interface**: Interactive Streamlit app for real-time predictions
- **Data Persistence**: MongoDB integration for storing prediction records

## 🏗️ Architecture

```
Diabetes Prediction System
├── train_model.py          # ML model training pipeline
├── app.py                  # Streamlit web application
├── database.py             # MongoDB integration
├── Datasets/               # Patient health datasets
├── models/                 # Trained models & preprocessors
└── requirements.txt        # Project dependencies
```

## 🚀 Features

- **Multiple ML Algorithms**
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier

- **Data Preprocessing**
  - Missing value handling
  - Categorical feature encoding (gender, smoking status)
  - Feature scaling with StandardScaler
  - Train-test split with stratification

- **Model Evaluation**
  - Cross-validation scoring
  - Accuracy metrics
  - Model persistence (pickle files)

- **User Interface**
  - Streamlit-based web application
  - Real-time prediction interface
  - Healthcare analytics dashboard
  - Clean, centered layout

- **Backend Infrastructure**
  - Cloud MongoDB database
  - Patient prediction history storage
  - Scalable architecture

## 📋 Prerequisites

- Python 3.8+
- MongoDB Atlas account (for database)
- pip package manager

## 🔧 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/sanju-bot/Diabetes-Prediction-System.git
   cd Diabetes-Prediction-System
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   
   # On Windows
   .venv\Scripts\activate
   
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   # Copy the example file
   cp .env.example .env
   
   # Edit .env with your MongoDB credentials
   # MONGODB_URI=your_connection_string
   ```

## 📊 Usage

### Training the Model

```bash
python train_model.py
```

This script will:
- Load the diabetes dataset from `Datasets/`
- Preprocess and encode categorical variables
- Train multiple classification models
- Save the best model and preprocessors to `models/`

**Output files created:**
- `models/best_model.pkl` - Trained classifier
- `models/scaler.pkl` - Feature scaler
- `models/feature_names.pkl` - Feature names
- `models/gender_encoder.pkl` - Gender label encoder
- `models/smoking_encoder.pkl` - Smoking status encoder

### Running the Web Application

```bash
streamlit run app.py
```

The application will start at `http://localhost:8501/`

**Features:**
- Input patient health metrics
- Get real-time diabetes predictions
- View prediction confidence scores
- Store predictions in MongoDB

## 📁 Project Structure

```
Diabetes-Prediction-System/
│
├── train_model.py              # Model training script
├── app.py                      # Streamlit web app
├── database.py                 # MongoDB configuration
├── main.py                     # (Optional) Additional functionality
│
├── Datasets/
│   └── diabetes_prediction_dataset.csv   # Training dataset
│
├── models/                     # Trained model files (gitignored)
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   ├── gender_encoder.pkl
│   └── smoking_encoder.pkl
│
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
├── .gitignore                 # Git ignore rules
└── README.md                  # Project documentation
```

## 🔐 Security

⚠️ **Important**: Never commit sensitive credentials to the repository.

- MongoDB connection string is stored in `.env` (not tracked by git)
- Use `.env.example` as a template for setup
- Add `.env` to `.gitignore` (already configured)

## 📊 Dataset

The project uses the **Diabetes Prediction Dataset** containing:
- Patient demographics (age, gender)
- Health metrics (blood pressure, glucose levels)
- Lifestyle factors (smoking status, physical activity)
- Medical history

**Location**: `Datasets/diabetes_prediction_dataset.csv`

## 🤖 Machine Learning Pipeline

1. **Data Loading**: Read CSV dataset with pandas
2. **Data Cleaning**: Handle missing values with dropna()
3. **Feature Encoding**: Convert categorical variables to numeric
4. **Feature Scaling**: Normalize features with StandardScaler
5. **Model Training**: Train multiple classifiers
6. **Cross-Validation**: Evaluate with k-fold validation
7. **Model Selection**: Choose best performing model
8. **Model Serialization**: Save with pickle

## 📈 Model Performance

Models are evaluated using:
- Accuracy Score
- Cross-Validation Score
- Train-Test Split Validation

## 🛠️ Technologies Used

| Category | Technology |
|----------|-----------|
| **ML & Data** | pandas, scikit-learn, numpy |
| **Visualization** | matplotlib |
| **Web Framework** | Streamlit |
| **Database** | MongoDB Atlas |
| **Environment** | Python 3.8+, pip |

## 🚀 Deployment

### Local Deployment
```bash
streamlit run app.py
```

### Cloud Deployment Options
- **Streamlit Cloud**: Deploy free at [share.streamlit.io](https://share.streamlit.io)
- **Heroku**: Container-based deployment
- **AWS/GCP/Azure**: Traditional cloud hosting

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Sanju Raja**
- GitHub: [@sanju-bot](https://github.com/sanju-bot)

## 📧 Contact

For questions or suggestions, feel free to open an issue or reach out through GitHub.

## 🙏 Acknowledgments

- Scikit-learn documentation and community
- Streamlit framework and documentation
- MongoDB Atlas for database hosting
- Healthcare dataset providers

---

**Last Updated**: May 2026
