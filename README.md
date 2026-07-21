# masters_thesis_plan# Master's Thesis Proposal (Draft)

## Working Title

**Personalized Multimodal Anomaly Detection for Continuous Health Monitoring in Older Adults Using Public Physiological and Behavioral Datasets**

---

# Motivation

The world's elderly population is increasing rapidly, creating a growing need for continuous health monitoring systems that can identify health deterioration before emergency situations occur.

Current consumer wearable devices mainly rely on simple threshold-based alarms (heart rate too high, fall detected, low oxygen, etc.). These approaches often generate false alarms and fail to consider each individual's normal daily behavior.

Instead of detecting a single event such as a fall, this research investigates whether machine learning algorithms can learn an individual's normal physiological and behavioral patterns and detect meaningful deviations that may require attention.

---

# Research Problem

Can a machine learning model learn an individual's normal physiological and behavioral patterns from multimodal sensor data and detect anomalies that may indicate declining health or unusual conditions?

---

# Research Objectives

The objectives of this thesis are:

- Study existing anomaly detection techniques for healthcare.
- Collect and combine multiple publicly available datasets.
- Develop a multimodal data preprocessing pipeline.
- Design and implement one or more anomaly detection algorithms.
- Compare different anomaly detection approaches.
- Evaluate detection performance using benchmark datasets.
- Discuss how the proposed algorithm could be integrated into a future wearable and mobile monitoring system.

---

# Proposed Sensor Modalities

Rather than relying on a single sensor, this work investigates multiple physiological and behavioral signals.

Possible modalities include:

## Physiological

- Heart Rate (HR)
- Heart Rate Variability (HRV)
- Blood Oxygen (SpO₂)
- Body/Skin Temperature
- Respiratory Rate (if available)

## Behavioral

- Accelerometer
- Gyroscope
- Step Count
- Physical Activity
- Walking Pattern
- Sitting/Lying Duration
- Sleep Information (if available)

---

# Candidate Public Datasets

The thesis will utilize publicly available datasets instead of collecting new hardware data.

Potential datasets include:

## Physiological

- PhysioNet
- MIMIC
- BIDMC
- IEEE SPC datasets

## Human Activity

- PAMAP2
- WISDM
- MobiAct
- UCI HAR
- UniMiB SHAR

## Elderly / Fall Related

- SisFall
- UP-FALL
- FARSEEING
- SmartFall

Multiple datasets may be combined depending on compatibility.

---

# Machine Learning Focus

Possible algorithms include:

Traditional ML

- Isolation Forest
- One-Class SVM
- Local Outlier Factor
- Gaussian Mixture Models

Deep Learning

- Autoencoders
- LSTM Autoencoders
- Variational Autoencoders
- Transformer-based anomaly detection
- Temporal Convolution Networks

The thesis will compare suitable approaches and evaluate their strengths and weaknesses.

---

# Expected Contributions

This thesis aims to contribute:

- A multimodal data fusion pipeline.
- A personalized anomaly detection framework.
- Performance comparison of multiple anomaly detection algorithms.
- Evaluation using multiple public datasets.
- Recommendations for real-world elderly monitoring systems.

---

# Future Product Vision (Outside Thesis)

The thesis represents the algorithmic foundation of a future commercial system.

Future implementation may include:

- Custom wearable bracelet
- Mobile application
- Cloud synchronization
- Real-time anomaly detection
- Caregiver notification
- Emergency escalation
- Personalized health profile
- Long-term health trend analysis

---

# Why This Fits an Algorithms Major

The primary contribution of this research is **algorithm design and evaluation**, rather than hardware development.

The thesis focuses on:

- Machine Learning
- Time-series Analysis
- Pattern Recognition
- Data Fusion
- Anomaly Detection
- Performance Evaluation
- Explainable AI (optional)

Hardware implementation is intentionally left as future work.

---

# Tentative Timeline

## Literature Review

- Healthcare anomaly detection
- Human activity recognition
- Wearable sensing
- Machine learning methods

---

## Dataset Collection

- Identify public datasets
- Compare modalities
- Clean and normalize data
- Merge compatible datasets

---

## Algorithm Development

- Baseline models
- Personalized anomaly detection
- Model optimization

---

## Evaluation

Compare methods using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- False Alarm Rate
- Detection Delay

---

## Thesis Writing

- Methodology
- Results
- Discussion
- Limitations
- Future Work

---

# Long-Term Vision

This thesis is intended to become the intelligent core of a future elderly monitoring platform.

The long-term product will combine wearable sensors, mobile devices, and machine learning to provide continuous personalized health monitoring capable of identifying physiological and behavioral anomalies that may require timely attention.

---

# Recommended Sensor Parameters for the Thesis

The objective of this thesis is **not** to diagnose specific diseases or detect a single event (e.g., falls). Instead, the focus is on developing a **personalized multimodal anomaly detection algorithm** capable of identifying deviations from an individual's normal physiological and behavioral patterns that may indicate a need for further attention.

The following parameters have been selected based on three criteria:

- Availability in public datasets
- Relevance to elderly health monitoring
- Suitability for machine learning and anomaly detection

---

## High Priority Parameters (Core Dataset)

These parameters should form the foundation of the proposed anomaly detection framework.

### ❤️ Heart Rate (HR)

**Purpose**

- Monitor cardiovascular activity.
- Learn an individual's normal physiological baseline.
- Detect abnormal increases or decreases relative to personal history.

**Reason**

Heart rate is one of the most widely available physiological measurements in wearable datasets and provides valuable information when combined with activity data.

---

### 🚶 Accelerometer

**Purpose**

- Measure body movement.
- Detect changes in daily activity.
- Estimate physical activity levels.
- Monitor sedentary behavior.

**Reason**

Movement patterns often change before noticeable health deterioration and are essential for understanding daily routines.

---

### 🧭 Gyroscope

**Purpose**

- Measure body orientation.
- Analyze posture.
- Improve activity recognition.
- Complement accelerometer measurements.

**Reason**

Using both accelerometer and gyroscope data significantly improves behavioral modeling and anomaly detection accuracy.

---

### 🌡️ Skin / Body Temperature

**Purpose**

- Detect abnormal temperature deviations.
- Monitor potential physiological changes.
- Complement heart rate information.

**Reason**

Temperature changes may indicate illness or infection and become more informative when analyzed together with other physiological signals.

---

### 🫁 Blood Oxygen Saturation (SpO₂)

**Purpose**

- Monitor oxygen saturation levels.
- Detect respiratory-related deviations.
- Complement heart rate measurements.

**Reason**

SpO₂ is commonly available in modern wearable devices and provides valuable physiological information, particularly when combined with heart rate and activity.

---

## Medium Priority Parameters (Recommended)

These parameters enhance personalization but may not be available in every dataset.

### 👣 Step Count

**Purpose**

- Measure daily activity.
- Detect long-term reduction in mobility.
- Monitor lifestyle changes.

---

### 😴 Sleep Duration / Sleep Quality

**Purpose**

- Learn normal sleep patterns.
- Detect changes in sleep behavior.
- Identify prolonged disturbances.

---

### ❤️ Heart Rate Variability (HRV)

**Purpose**

- Measure autonomic nervous system activity.
- Monitor recovery and physiological stress.
- Improve personalized baseline modeling.

---

## Optional Parameters

These parameters are useful if available but are not essential to the proposed framework.

### 🌬️ Respiratory Rate

Useful for identifying respiratory-related physiological changes.

---

### 📈 ECG

Provides richer cardiac information but is considerably more complex than heart-rate-based monitoring and is not required for the proposed research.

---

# Parameters Excluded from the Thesis Scope

The following parameters are intentionally excluded to maintain a realistic and achievable research scope.

| Parameter | Reason for Exclusion |
|-----------|----------------------|
| Blood Pressure | Continuous public datasets are limited; wearable measurements are less common. |
| Blood Glucose | Outside the scope of this research and belongs to a different medical domain. |
| EEG | Requires specialized sensors and substantially different machine learning approaches. |
| EMG | Too specialized for the objectives of this thesis. |
| GPS / Location | Raises privacy concerns and is not essential for personalized anomaly detection. |

---

# Target Multimodal Signal Set

The ideal dataset (or combination of datasets) should include as many of the following signals as possible:

- Heart Rate (HR)
- Accelerometer
- Gyroscope
- Skin / Body Temperature
- Blood Oxygen Saturation (SpO₂)
- Step Count
- Sleep Duration / Sleep Quality
- Heart Rate Variability (HRV) *(optional)*
- Respiratory Rate *(optional)*

---

# Dataset Selection Strategy

Rather than searching for a single perfect dataset, the research will identify multiple publicly available datasets that collectively provide the required physiological and behavioral parameters.

The proposed strategy is:

1. Select one **primary multimodal dataset** for algorithm development.
2. Use one or more **secondary datasets** for external validation and robustness testing.
3. Evaluate whether the proposed anomaly detection algorithm generalizes across different datasets and populations.

This approach reflects real-world research practice and avoids relying on a single dataset with limited coverage.

---