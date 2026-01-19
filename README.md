# Emotion Detection using CNN + MTCNN

A real-time facial emotion detection system built using Convolutional Neural Networks (CNN) and MTCNN for accurate face detection.  
The application is deployed using Streamlit to provide an interactive and user-friendly interface.

This project demonstrates practical implementation of deep learning, computer vision, and model deployment concepts suitable for industry-level evaluation.

---

## 📌 Project Overview

Facial emotion recognition plays an important role in applications such as:
- Human–Computer Interaction (HCI)
- Mental health monitoring
- Smart surveillance systems
- Customer sentiment analysis

This system:
- Detects faces in images using MTCNN
- Classifies emotions using a CNN trained on RAF-DB
- Displays emotion predictions along with confidence scores

---

## 🚀 Features

- Upload and use a trained `.keras` CNN model
- Robust face detection using MTCNN
- Emotion prediction with probability/confidence scores
- Interactive and clean Streamlit UI
- Modular and scalable project structure
- Easy local deployment

---

## 🧠 Emotions Supported

The model recognizes the following facial emotions:

- Angry  
- Disgust  
- Fear  
- Happy  
- Sad  
- Surprise  
- Neutral  

---

## 🗂️ Dataset

- RAF-DB (Real-world Affective Faces Database)
- Contains real-world facial expressions with annotated emotion labels
- Preprocessing steps include:
  - Face detection and alignment
  - Grayscale conversion
  - Image resizing
  - Normalization

> Note: The dataset is not included in this repository due to licensing restrictions.

---

## 🛠️ Tech Stack

| Category | Technologies |
|--------|-------------|
| Language | Python |
| Deep Learning | TensorFlow, Keras |
| Face Detection | MTCNN |
| Computer Vision | OpenCV |
| Deployment | Streamlit |
| Model Format | `.keras` |


