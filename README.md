# Master's Thesis Proposal (Draft)

## Working Title

**Personalized Multimodal Anomaly Detection for Continuous Health Monitoring in Older Adults Using Public Physiological and Behavioral Datasets**

---

# Motivation

The world's elderly population is increasing rapidly, creating a growing need for continuous health monitoring systems that can identify health deterioration before emergency situations occur.

Current consumer wearable devices mainly rely on simple threshold-based alarms (heart rate too high, fall detected, low oxygen, etc.). These approaches often generate false alarms and fail to consider each individual's normal daily behavior.

Instead of detecting a single event such as a fall, this research investigates whether machine learning algorithms can learn an individual's normal physiological and behavioral patterns and detect meaningful deviations that may require attention.

The thesis is about people aged **60 and over**.

---

# Research Problem

Can a machine learning model learn an individual's normal physiological and behavioral patterns from multimodal sensor data and detect deviations that may need attention, with fewer false alarms than the same limits for everyone?

---

# Research Objectives

The objectives of this thesis are:

- Study existing anomaly detection techniques for healthcare.
- Collect several publicly available datasets and test the same method on each of them separately.
- Develop a multimodal data preprocessing pipeline.
- Sort the parameters into two priority levels with clear rules.
- Design and implement one or more anomaly detection algorithms.
- Compare different anomaly detection approaches.
- Evaluate detection performance with designed changes and with real alerts.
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
- Respiratory Rate

## Behavioral

- Accelerometer
- Gyroscope
- Step Count
- Physical Activity
- Walking Pattern
- Sitting/Lying Duration
- Sleep Information (if available)

The status of each parameter is in [thesis/README.md](thesis/README.md#parameters).

---

# Public Datasets

The thesis uses publicly available datasets instead of collecting new hardware data. A dataset is used for the main results only if it has several weeks of daily measurements from people aged 60 and over.

| Dataset | People and age | What it gives | Role |
|---------|----------------|---------------|------|
| RESILIENT | 73 people, 72 to 99 (3 unknown) | Heart rate, breathing, HRV, steps, sleep | Building and comparing the methods |
| TIHM | 56 people, 70 and over | Home motion, heart rate, temperature, 608 alerts | Final test with real alerts |
| MAISON-LLF | 18 people, 60 to 94 | Daily accelerometer, heart rate and sleep summaries | Possible extra test |
| CAREUP-IC | 65 people, 60 to 86 | Heart rate and breathing in sleep (18 people) | Possible extra test |
| HAR70+ | 18 people, 70 to 95 | Labelled sitting, lying and walking | Activity recognition only |

The datasets are not merged, because they were measured with different devices. General datasets such as PhysioNet, PAMAP2, WISDM or SisFall can be used as background in the literature review.

---

# Machine Learning Focus

Possible algorithms include:

Traditional ML

- Personal baseline with the priority rule (proposed method)
- Moving average (EWMA)
- Isolation Forest
- One-Class SVM
- Local Outlier Factor (optional)
- Gaussian Mixture Models (optional)

Neural networks

- Autoencoder

LSTM autoencoders, variational autoencoders, transformers and temporal convolution networks are covered in the literature review. They need more data than about 70 people with one row per day.

The thesis will compare suitable approaches and evaluate their strengths and weaknesses.

---

# Expected Contributions

This thesis aims to contribute:

- A multimodal data fusion pipeline.
- A two-level priority rule, in which supporting signals can change the score but never decide alone.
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
- Bring every dataset into the same daily format

---

## Algorithm Development

- Baseline models
- Personalized anomaly detection
- Model optimization

---

## Evaluation

Compare methods using:

With designed changes (RESILIENT):

- Share of changes found, next to the share flagged without a change
- False Alarm Rate
- Detection Delay

With real alerts (TIHM):

- Precision
- Recall
- F1-score
- ROC-AUC

Accuracy is not used, because most days are normal. A method that never warns would still get a high accuracy.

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

The following parameters have been selected based on four criteria:

- Can a phone or a wearable measure it without a separate device?
- Is it a vital sign, or does it describe movement or sleep?
- Availability in public datasets
- Relevance to elderly health monitoring

---

## Priority 1: Deciders

These are vital signs or direct signs of how the body works. Only these parameters can trigger a check-in. All have weight 1, except HRV with weight 0.5, because HRV is not one of the vital signs in the hospital score NEWS2.

### ❤️ Heart Rate (HR)

**Purpose**

- Monitor cardiovascular activity.
- Learn an individual's normal physiological baseline.
- Detect abnormal increases or decreases relative to personal history.

**Reason**

Heart rate is one of the most widely available physiological measurements in wearable datasets and provides valuable information when combined with activity data.

---

### 🌬️ Respiratory Rate

**Purpose**

- Monitor breathing during sleep.
- Detect respiratory-related deviations.

**Reason**

Breathing rate is a vital sign and is available for 60 people in RESILIENT with at least 28 days.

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

SpO₂ is a vital sign. Many modern wearables measure it, and it is most useful together with heart rate and activity.

It is part of the design, but the available datasets do not have enough good SpO₂ data to test it.

---

### ❤️ Heart Rate Variability (HRV)

**Purpose**

- Measure autonomic nervous system activity.
- Monitor recovery and physiological stress.
- Improve personalized baseline modeling.

---

## Priority 2: Supporters

These parameters describe movement and sleep. They add value, but they cannot be the decision maker. This is the same for the phone and the bracelet.

### 🚶 Accelerometer

**Purpose**

- Measure body movement.
- Detect changes in daily activity.
- Estimate physical activity levels.
- Monitor sedentary behavior.

**Reason**

Movement helps to understand daily routines. For example, a faster heart is less surprising on a busy day than on a quiet day.

---

### 🧭 Gyroscope

**Purpose**

- Measure how the device turns.
- Help to recognize posture.
- Improve activity recognition.
- Complement accelerometer measurements.

**Reason**

The accelerometer and gyroscope measure how the phone or bracelet moves. Together they can improve the recognition of activities such as sitting, standing and walking. In this thesis they are supporting signals: they add context to the vital signs, but do not trigger a check-in on their own.

---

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

## How the Two Levels Work Together

The final score of a day is

```math
S = D\,(1 + 0.25\,C)
```

- **D** comes only from the deciders. It shows how far today is from the person's own normal.
- **C** comes only from the supporters and lies between −1 and 1. Moving less than usual or unusual sleep raises it. Moving more than usual lowers it.

If the deciders are normal, D is 0 and the score is 0, whatever the supporters show. The supporters can change the score by at most 25 %. The formulas and proofs are in `thesis/METHOD.md`.

**Phone without a bracelet:** a phone has no deciders. If the person moves much less than usual for several days, the app asks a gentle question ("How are you?"). This is a separate and weaker rule.

---

## Optional Parameters

This parameter is useful if available but is not essential to the proposed framework.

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

**Priority 1**

- Heart Rate (HR)
- Respiratory Rate
- Skin / Body Temperature
- Blood Oxygen Saturation (SpO₂)
- Heart Rate Variability (HRV)

**Priority 2**

- Accelerometer
- Gyroscope
- Step Count
- Physical Activity
- Sleep Duration / Sleep Quality

---

# Dataset Selection Strategy

Rather than searching for a single perfect dataset, the research will identify multiple publicly available datasets that collectively provide the required physiological and behavioral parameters.

The proposed strategy is:

1. Use RESILIENT as the **primary multimodal dataset** for algorithm development.
2. Freeze the settings, then use TIHM as the **secondary dataset** for the final test. MAISON-LLF and CAREUP-IC are possible extra tests.
3. Evaluate whether the proposed anomaly detection algorithm generalizes across different datasets and populations.

This approach reflects real-world research practice and avoids relying on a single dataset with limited coverage.

---