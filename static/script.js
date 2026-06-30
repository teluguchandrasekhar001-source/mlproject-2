// ============================================
// VOICE GENDER RECOGNITION - FRONTEND
// ============================================

// Global Variables
let mediaRecorder;
let audioChunks = [];
let isRecording = false;
let audioContext;
let analyser;
let dataArray;
let animationId;

// API Configuration
const API_URL = window.location.origin;

// DOM Elements
const recordButton = document.getElementById('recordButton');
const micIcon = document.getElementById('micIcon');
const statusText = document.getElementById('statusText');
const visualizer = document.getElementById('visualizer');
const fileInput = document.getElementById('fileInput');
const resultsSection = document.getElementById('resultsSection');
const loadingOverlay = document.getElementById('loadingOverlay');
const toggleFeatures = document.getElementById('toggleFeatures');
const featuresDetails = document.getElementById('featuresDetails');
const tryAgainButton = document.getElementById('tryAgainButton');

// ============================================
// INITIALIZATION
// ============================================

document.addEventListener('DOMContentLoaded', () => {
    // Initialize event listeners
    recordButton.addEventListener('click', toggleRecording);
    fileInput.addEventListener('change', handleFileUpload);
    toggleFeatures.addEventListener('click', toggleFeaturesDisplay);
    tryAgainButton.addEventListener('click', resetApp);
    
    // Setup visualizer canvas
    setupVisualizer();
});

// ============================================
// RECORDING FUNCTIONS
// ============================================

async function toggleRecording() {
    if (!isRecording) {
        await startRecording();
    } else {
        stopRecording();
    }
}

async function startRecording() {
    try {
        // Request microphone access
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        
        // Setup MediaRecorder
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];
        
        mediaRecorder.ondataavailable = (event) => {
            audioChunks.push(event.data);
        };
        
        mediaRecorder.onstop = async () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
            await sendAudioForPrediction(audioBlob);
            
            // Stop all tracks
            stream.getTracks().forEach(track => track.stop());
        };
        
        // Start recording
        mediaRecorder.start();
        isRecording = true;
        
        // Update UI
        recordButton.classList.add('recording');
        micIcon.className = 'fas fa-stop';
        statusText.textContent = 'Recording... Click to stop';
        statusText.style.color = '#ef4444';
        
        // Setup audio visualization
        setupAudioVisualization(stream);
        
    } catch (error) {
        console.error('Error accessing microphone:', error);
        alert('Could not access microphone. Please ensure you have granted permission.');
    }
}

function stopRecording() {
    if (mediaRecorder && isRecording) {
        mediaRecorder.stop();
        isRecording = false;
        
        // Update UI
        recordButton.classList.remove('recording');
        micIcon.className = 'fas fa-microphone';
        statusText.textContent = 'Processing your voice...';
        statusText.style.color = '#94a3b8';
        
        // Stop visualization
        if (animationId) {
            cancelAnimationFrame(animationId);
        }
    }
}

// ============================================
// FILE UPLOAD
// ============================================

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (file) {
        statusText.textContent = 'Processing uploaded file...';
        sendAudioForPrediction(file);
    }
}

// ============================================
// API COMMUNICATION
// ============================================

async function sendAudioForPrediction(audioBlob) {
    const startTime = Date.now();
    
    try {
        // Show loading overlay
        loadingOverlay.classList.add('active');
        
        // Create form data
        const formData = new FormData();
        formData.append('audio', audioBlob, 'recording.wav');
        
        // Send to API
        const response = await fetch(`${API_URL}/api/predict`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Prediction failed');
        }
        
        const result = await response.json();
        
        // Calculate processing time
        const processingTime = ((Date.now() - startTime) / 1000).toFixed(2);
        
        // Hide loading overlay with a slight delay for better UX
        setTimeout(() => {
            loadingOverlay.classList.remove('active');
            // Display results
            displayResults(result, processingTime);
        }, 500);
        
    } catch (error) {
        console.error('Error:', error);
        // Hide loading overlay immediately on error
        loadingOverlay.classList.remove('active');
        alert('Error analyzing voice. Please try again.');
        statusText.textContent = 'Click the microphone to start recording';
    }
}

// ============================================
// RESULTS DISPLAY
// ============================================

function displayResults(result, processingTime) {
    // Show results section
    resultsSection.style.display = 'block';
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
    
    // Update gender result
    const genderLabel = document.getElementById('genderLabel');
    const genderIcon = document.getElementById('genderIcon');
    const confidenceFill = document.getElementById('confidenceFill');
    const confidenceValue = document.getElementById('confidenceValue');
    
    const gender = result.gender.toUpperCase();
    const confidence = (result.confidence * 100).toFixed(1);
    
    genderLabel.textContent = gender;
    confidenceValue.textContent = `${confidence}%`;
    
    // Animate confidence bar
    setTimeout(() => {
        confidenceFill.style.width = `${confidence}%`;
    }, 100);
    
    // Update icon based on gender
    if (result.gender.toLowerCase() === 'male') {
        genderIcon.classList.add('male');
        genderIcon.innerHTML = '<i class="fas fa-mars"></i>';
    } else {
        genderIcon.classList.add('female');
        genderIcon.innerHTML = '<i class="fas fa-venus"></i>';
    }
    
    // Update model info
    document.getElementById('modelName').textContent = result.model_name;
    document.getElementById('modelAccuracy').textContent = `${(result.model_accuracy * 100).toFixed(1)}%`;
    document.getElementById('processingTime').textContent = `${processingTime}s`;
    
    // Display features
    displayFeatures(result.features);
}

function displayFeatures(features) {
    const featuresGrid = document.getElementById('featuresGrid');
    featuresGrid.innerHTML = '';
    
    // Sort features by name
    const sortedFeatures = Object.entries(features).sort((a, b) => a[0].localeCompare(b[0]));
    
    sortedFeatures.forEach(([name, value]) => {
        const featureItem = document.createElement('div');
        featureItem.className = 'feature-item';
        featureItem.innerHTML = `
            <div class="feature-name">${name}</div>
            <div class="feature-value">${typeof value === 'number' ? value.toFixed(6) : value}</div>
        `;
        featuresGrid.appendChild(featureItem);
    });
}

function toggleFeaturesDisplay() {
    const isVisible = featuresDetails.style.display !== 'none';
    featuresDetails.style.display = isVisible ? 'none' : 'block';
    
    const icon = toggleFeatures.querySelector('i');
    icon.className = isVisible ? 'fas fa-chevron-down' : 'fas fa-chevron-up';
    toggleFeatures.innerHTML = isVisible 
        ? '<i class="fas fa-chevron-down"></i> View Extracted Features'
        : '<i class="fas fa-chevron-up"></i> Hide Features';
}

// ============================================
// AUDIO VISUALIZATION
// ============================================

function setupVisualizer() {
    const canvas = visualizer;
    const ctx = canvas.getContext('2d');
    
    // Set canvas size
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    
    // Draw initial state
    ctx.fillStyle = 'rgba(99, 102, 241, 0.1)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function setupAudioVisualization(stream) {
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    analyser = audioContext.createAnalyser();
    const source = audioContext.createMediaStreamSource(stream);
    
    source.connect(analyser);
    analyser.fftSize = 256;
    
    const bufferLength = analyser.frequencyBinCount;
    dataArray = new Uint8Array(bufferLength);
    
    drawVisualization();
}

function drawVisualization() {
    if (!isRecording) return;
    
    animationId = requestAnimationFrame(drawVisualization);
    
    analyser.getByteFrequencyData(dataArray);
    
    const canvas = visualizer;
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    
    // Clear canvas
    ctx.fillStyle = 'rgba(15, 23, 42, 0.3)';
    ctx.fillRect(0, 0, width, height);
    
    // Draw bars
    const barWidth = (width / dataArray.length) * 2.5;
    let barHeight;
    let x = 0;
    
    for (let i = 0; i < dataArray.length; i++) {
        barHeight = (dataArray[i] / 255) * height;
        
        // Create gradient
        const gradient = ctx.createLinearGradient(0, height - barHeight, 0, height);
        gradient.addColorStop(0, '#6366f1');
        gradient.addColorStop(0.5, '#8b5cf6');
        gradient.addColorStop(1, '#ec4899');
        
        ctx.fillStyle = gradient;
        ctx.fillRect(x, height - barHeight, barWidth, barHeight);
        
        x += barWidth + 1;
    }
}

// ============================================
// RESET FUNCTION
// ============================================

function resetApp() {
    // Hide results
    resultsSection.style.display = 'none';
    
    // Reset status
    statusText.textContent = 'Click the microphone to start recording';
    statusText.style.color = '#94a3b8';
    
    // Clear file input
    fileInput.value = '';
    
    // Reset features display
    featuresDetails.style.display = 'none';
    toggleFeatures.innerHTML = '<i class="fas fa-chevron-down"></i> View Extracted Features';
    
    // Reset gender icon
    const genderIcon = document.getElementById('genderIcon');
    genderIcon.classList.remove('male', 'female');
    genderIcon.innerHTML = '<i class="fas fa-user"></i>';
    
    // Reset confidence bar
    document.getElementById('confidenceFill').style.width = '0%';
    
    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ============================================
// UTILITY FUNCTIONS
// ============================================

// Check browser compatibility
if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert('Your browser does not support audio recording. Please use a modern browser like Chrome, Firefox, or Edge.');
    recordButton.disabled = true;
}

// Handle window resize for canvas
window.addEventListener('resize', () => {
    setupVisualizer();
});
