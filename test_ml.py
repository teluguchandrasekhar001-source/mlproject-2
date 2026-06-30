#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test script for Voice Gender Recognition ML Agent
"""

import requests
import numpy as np
from scipy.io import wavfile
import os
import sys

def test_ml_model():
    """Test the ML model with generated audio"""
    
    print("\n" + "="*60)
    print("🧪 TESTING VOICE GENDER RECOGNITION ML AGENT")
    print("="*60 + "\n")
    
    # Create test audio file (male voice frequency ~150Hz)
    print("📁 Creating test audio file...")
    sr = 16000  # Sample rate
    duration = 3  # 3 seconds
    t = np.linspace(0, duration, int(sr * duration))
    
    # Generate male voice (lower frequency)
    frequency_male = 120  # Hz
    audio_male = np.sin(2 * np.pi * frequency_male * t)
    audio_male = (audio_male * 32767).astype(np.int16)
    
    # Generate female voice (higher frequency)
    frequency_female = 200  # Hz
    audio_female = np.sin(2 * np.pi * frequency_female * t)
    audio_female = (audio_female * 32767).astype(np.int16)
    
    # Save test files
    male_file = 'test_male.wav'
    female_file = 'test_female.wav'
    
    wavfile.write(male_file, sr, audio_male)
    wavfile.write(female_file, sr, audio_female)
    print(f"✓ Created: {male_file}")
    print(f"✓ Created: {female_file}\n")
    
    # Test API endpoint
    api_url = 'http://localhost:5000/api/predict'
    
    test_cases = [
        {'file': male_file, 'expected': 'Male'},
        {'file': female_file, 'expected': 'Female'}
    ]
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"Test {i}: {test_case['file']} (Expected: {test_case['expected']})")
        print("-" * 60)
        
        try:
            with open(test_case['file'], 'rb') as f:
                files = {'audio': f}
                response = requests.post(api_url, files=files, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                
                print(f"✓ API Response: {response.status_code}")
                print(f"  Gender: {result['gender'].upper()}")
                print(f"  Confidence: {result['confidence']:.2%}")
                print(f"  Model: {result['model_name']}")
                print(f"  Model Accuracy: {result['model_accuracy']:.2%}")
                print(f"  Features Extracted: {len(result['features'])}")
                
                # Check if prediction is correct
                is_correct = result['gender'].lower() == test_case['expected'].lower()
                status = "✅ PASS" if is_correct else "❌ FAIL"
                print(f"  {status}")
                
                results.append({
                    'test': test_case['file'],
                    'passed': is_correct,
                    'predicted': result['gender'],
                    'expected': test_case['expected'],
                    'confidence': result['confidence']
                })
            else:
                print(f"✗ API Error: {response.status_code}")
                print(f"  Response: {response.text}")
                results.append({
                    'test': test_case['file'],
                    'passed': False,
                    'error': response.text
                })
        
        except Exception as e:
            print(f"✗ Request Failed: {str(e)}")
            results.append({
                'test': test_case['file'],
                'passed': False,
                'error': str(e)
            })
        
        print()
    
    # Test health endpoint
    print("Testing Health Endpoint")
    print("-" * 60)
    try:
        response = requests.get('http://localhost:5000/api/health', timeout=10)
        if response.status_code == 200:
            health = response.json()
            print(f"✓ API Health: OK")
            print(f"  Model Loaded: {health['model_loaded']}")
            print(f"  Model Accuracy: {health['accuracy']:.2%}")
            print(f"  Status: {health['status']}")
        else:
            print(f"✗ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"✗ Health check error: {str(e)}")
    
    print()
    
    # Summary
    print("="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for r in results if r.get('passed', False))
    total = len(results)
    
    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success Rate: {(passed/total)*100:.1f}%")
    
    for result in results:
        status = "✅" if result.get('passed', False) else "❌"
        if result.get('passed'):
            print(f"{status} {result['test']}: Predicted {result['predicted']} (Expected {result['expected']}) - {result['confidence']:.1%}")
        else:
            print(f"{status} {result['test']}: {result.get('error', 'Failed')}")
    
    print("="*60 + "\n")
    
    # Cleanup
    if os.path.exists(male_file):
        os.remove(male_file)
    if os.path.exists(female_file):
        os.remove(female_file)
    
    return passed == total

if __name__ == '__main__':
    try:
        success = test_ml_model()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"Test failed with error: {str(e)}")
        sys.exit(1)
