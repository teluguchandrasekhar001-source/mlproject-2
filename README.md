# 🎤 Voice Gender Recognition Web Application

A professional web application that uses machine learning to classify gender based on voice recordings. Features a beautiful HTML/CSS/JavaScript frontend and Flask API backend.

## 🚀 Quick Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)
[![Deploy to Heroku](https://www.herokucdn.com/deploy/button.svg)](https://heroku.com/deploy)
[![Deploy to Railway](https://railway.app/button.svg)](https://railway.app/new/template?template=https://github.com/teluguchandrasekhar001-source/voice)

> **Note:** After deployment, the app will be live and accessible from anywhere!

## ✨ Features

- 🎙️ **Real-time voice recording** with microphone
- 📁 **Audio file upload** support (WAV, MP3, etc.)
- 🧠 **Machine Learning powered** (98% accuracy)
- 🎨 **Beautiful UI** with animations and visualizations
- 📊 **Audio waveform visualization** during recording
- 🔬 **Feature extraction display** showing 20 acoustic features
- 📱 **Fully responsive** design
- 🚀 **Easy deployment** to any hosting platform

## 🛠️ Technology Stack

**Frontend:**
- HTML5
- CSS3 (Modern animations, gradients, responsive design)
- JavaScript (ES6+)
- Web Audio API for visualization

**Backend:**
- Python 3.8+
- Flask (Web framework)
- scikit-learn (Machine Learning)
- librosa (Audio processing)
- XGBoost, Random Forest (ML models)

## 📦 Installation

### Local Setup

1. **Clone or download this project**

2. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

3. **Ensure you have the dataset:**
   - Place `voice.csv` in the root directory
   - The model will train automatically on first run

4. **Run the application:**
```bash
python app.py
```

5. **Open your browser:**
   - Go to: `http://localhost:5000`

## 🚀 Deployment Options

### Option 1: Deploy to Heroku

1. **Create a `Procfile`:**
```
web: gunicorn app:app
```

2. **Create `runtime.txt`:**
```
python-3.11.0
```

3. **Deploy:**
```bash
heroku login
heroku create your-app-name
git init
git add .
git commit -m "Initial commit"
git push heroku master
```

### Option 2: Deploy to PythonAnywhere

1. Upload all files to PythonAnywhere
2. Create a new web app with Flask
3. Set working directory and WSGI configuration
4. Install dependencies from requirements.txt
5. Reload the web app

### Option 3: Deploy to Render

1. Connect your GitHub repository
2. Create a new Web Service
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `gunicorn app:app`
5. Deploy!

### Option 4: Deploy to Railway

1. Connect your GitHub repository
2. Add Python buildpack
3. Set start command: `gunicorn app:app -b 0.0.0.0:$PORT`
4. Deploy automatically

### Option 5: Deploy with Docker

1. **Create `Dockerfile`:**
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:5000"]
```

2. **Build and run:**
```bash
docker build -t voice-gender-recognition .
docker run -p 5000:5000 voice-gender-recognition
```

## 📁 Project Structure

```
voice-gender-recognition/
├── app.py                      # Flask API backend
├── gender_recognition.py       # Original Gradio version (optional)
├── voice.csv                   # Training dataset
├── best_gender_model.pkl       # Trained model (auto-generated)
├── label_encoder.pkl           # Label encoder (auto-generated)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── static/                     # Frontend files
│   ├── index.html             # Main HTML page
│   ├── style.css              # Styling and animations
│   └── script.js              # Frontend JavaScript
└── uploads/                    # Temporary audio files (auto-created)
```

## 🎯 How to Use

### Recording Voice:
1. Click the microphone button
2. Allow microphone access
3. Speak for 3-5 seconds
4. Click stop
5. View results instantly!

### Uploading Audio:
1. Click "Upload Audio File"
2. Select any audio file
3. View results instantly!

## 🔬 Technical Details

### Features Extracted (20 total):
- **Frequency parameters**: meanfreq, sd, median, Q25, Q75, IQR, skew, kurt
- **Spectral features**: sp.ent, sfm, mode, centroid
- **Fundamental frequency**: meanfun, minfun, maxfun
- **Dominant frequency**: meandom, mindom, maxdom, dfrange
- **Modulation**: modindx

### Machine Learning Models:
- Random Forest (Best: 98.42%)
- XGBoost (97.79%)
- KNN (70.50%)
- SVM (65.62%)

## 🌐 API Endpoints

### `GET /`
Returns the main HTML page

### `POST /api/predict`
**Request:**
- Content-Type: multipart/form-data
- Body: audio file

**Response:**
```json
{
  "success": true,
  "gender": "male",
  "confidence": 0.984,
  "features": { ... },
  "model_accuracy": 0.9842,
  "model_name": "RandomForestClassifier"
}
```

### `GET /api/health`
**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "accuracy": 0.9842
}
```

## 🎨 Customization

### Change Colors:
Edit CSS variables in `static/style.css`:
```css
:root {
    --primary-color: #6366f1;
    --secondary-color: #8b5cf6;
    /* Add your custom colors */
}
```

### Modify Model:
Edit `app.py` to add new ML models or change parameters.

## ⚠️ Important Notes

1. **Browser Support**: Chrome, Firefox, Edge, Safari (latest versions)
2. **HTTPS Required**: For microphone access on deployed sites
3. **File Size**: Audio files should be under 10MB
4. **Processing Time**: Usually < 2 seconds per prediction

## 🐛 Troubleshooting

### Microphone not working?
- Ensure HTTPS is enabled (required for microphone API)
- Check browser permissions
- Try different browser

### Model not loading?
- Ensure `voice.csv` is in the correct directory
- Check all dependencies are installed
- Model will train automatically on first run

### Deployment issues?
- Ensure all files are uploaded
- Check Python version compatibility
- Verify all dependencies in requirements.txt

## 📄 License

This project is for educational purposes. Feel free to modify and use as needed.

## 👨‍💻 Developer

Created with ❤️ using Flask, Machine Learning, and Modern Web Technologies

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

---

**Enjoy using the Voice Gender Recognition AI! 🎤**
