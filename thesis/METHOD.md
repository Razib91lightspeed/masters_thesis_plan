# The method: deciders and supporters

This page explains the formulas in `scripts/pokeme_detector.py`, version 3. The method finds unusual days for one person. It does not diagnose and does not detect emergencies.

## 1. Which parameter gets which role

Four yes/no questions are asked for each parameter $j$:

| | Question |
| --- | --- |
| $M_j$ | Can a phone or a wearable measure it without a separate device? |
| $V_j$ | Is it a vital sign or a direct sign of how the body works? |
| $C_j$ | Does it describe movement or sleep? |
| $A_j$ | Do at least 30 older people in our data have 28 days of it? |

```math
\text{role}(j)=
\begin{cases}
\text{left out} & \text{if } \neg M_j\\
\text{priority 1, decider} & \text{if } M_j \wedge V_j\\
\text{priority 2, supporter} & \text{if } M_j \wedge \neg V_j \wedge C_j
\end{cases}
```

$A_j$ does not change the role. It only says whether the role can be tested now.

| Role | Parameters |
| --- | --- |
| Priority 1, weight 1 | Heart rate, breathing rate, body temperature, blood oxygen |
| Priority 1, weight 0.5 | Heart rate variability (HRV) |
| Priority 2 | Steps, active hours, accelerometer, gyroscope, sleep duration |
| Left out | Blood pressure, glucose, weight, body water, muscle mass, grip strength |

**Why these weights.** The hospital score NEWS2 of the Royal College of Physicians uses breathing rate, oxygen, temperature, blood pressure, pulse and consciousness. Parameters that are part of NEWS2 get weight 1. HRV is not part of it and gets 0.5. The number 0.5 is a choice of this thesis. The score below is **not** a medical score.

## 2. Distance from the person's own normal

For person $i$, signal $j$ and day $t$, the value is $x_{ijt}$ (steps and HRV on a logarithmic scale). The normal comes from the 21 days that end one week before today:

```math
W_t=\{t-27,\dots,t-7\},\qquad
m_{ijt}=\mathrm{median}_{s\in W_t} x_{ijs},\qquad
\sigma_{ijt}=1.4826\cdot\mathrm{median}_{s\in W_t}\lvert x_{ijs}-m_{ijt}\rvert
```

```math
z_{ijt}=\frac{x_{ijt}-m_{ijt}}{\max(\sigma_{ijt},\sigma_j^{\min})\cdot r_j},\qquad \lvert z_{ijt}\rvert\le 8
```

$r_j$ puts all signals on the same scale: after dividing, 1 day in 10 lies beyond 1.28, as in a bell curve. It is learned from other people. The median is used because a few strange days hardly change it.

## 3. Decider score D

Signals that show the same thing form one family $f$. Resting, daytime and sleeping heart rate are three views of one heart, so they count once: $z_f$ is their mean, put on the same scale again. With the weights $w_f$ and the known families $K$:

```math
D_t=\left(\frac{\sum_{f\in K} w_f\,\lvert z_{ft}\rvert^{p}}{\sum_{f\in K} w_f}\right)^{1/p},\qquad p=4
```

This is a weighted power mean. With $p=1$, one strong change would disappear among the normal signals. With $p\to\infty$, only the largest change would count, and several small changes would be ignored. $p=4$ lies in between.

At least two priority 1 measurements are needed. Otherwise the answer is "not enough data".

## 4. Context C from the supporters

```math
C_t=\mathrm{clip}\left(\mathrm{mean}\left(-\frac{z_{\text{movement},t}}{3},\ \frac{\lvert z_{\text{sleep},t}\rvert-0.67}{3}\right),-1,\,1\right)
```

- Less movement than usual makes $C$ positive.
- More movement than usual makes $C$ negative, because it can explain a faster heart.
- Unusual sleep makes $C$ positive.
- Without supporters, $C=0$. If only one of the two is known, that one is used.

## 5. Final score

```math
\boxed{\,S_t=D_t\,(1+\beta\,C_t),\qquad \beta=0.25\,}\qquad\text{suggest a check-in if } S_t>\theta
```

$\theta$ is learned from other people, so that a person gets about one flag in two weeks on ordinary days.

## 6. What can be proved

**1. Supporters can never decide alone.** If all deciders are normal, $D_t=0$, and so $S_t=0\cdot(1+\beta C_t)=0\le\theta$ for every $C_t$.

**2. The influence of supporters is limited.** Because $-1\le C_t\le 1$:

```math
(1-\beta)\,D_t\le S_t\le(1+\beta)\,D_t
```

So if $D_t\le\theta/(1+\beta)=0.8\theta$, no supporter can cause a flag. If $D_t>\theta/(1-\beta)\approx1.33\theta$, no supporter can prevent one. Context only matters in between.

**3. Missing supporters do no harm.** Then $C_t=0$ and $S_t=D_t$.

**4. A larger change never lowers the score.** For every family, $\partial D_t/\partial\lvert z_{ft}\rvert\ge0$. Also $1+\beta C_t\ge0.75>0$, so $S_t$ grows with $D_t$.

**5. D is never extreme by itself.** A weighted power mean lies between its smallest and largest value: $\min_f\lvert z_{ft}\rvert\le D_t\le\max_f\lvert z_{ft}\rvert$. Missing families therefore do not lower or raise the score artificially.

**6. A slow change does not become normal at once.** The last 7 days are not in $W_t$. A change is compared with the time before it for at least 7 days.

`python3 scripts/pokeme_detector.py` checks these promises on 5,000 random days.

## 7. A phone without a wearable

A phone has no decider, so $S_t$ does not exist. A separate, weaker rule is used. With $E_t=0.3(-z_{\text{movement},t})+0.7E_{t-1}$:

```math
P_t=\min(E_t,E_{t-1},E_{t-2})
```

The code also divides $E_t$ by a constant, so that it stays on the scale of $z$.

$P_t$ is high only when little movement lasts for several days. It leads to a gentle question ("How are you?"), not to the normal check-in.

## 8. What is a choice, and what is evidence

| Part | Basis |
| --- | --- |
| Median and median deviation | Standard robust statistics |
| Vital signs as deciders | NEWS2 |
| Weight 0.5 for HRV, $p=4$, $\beta=0.25$, 21 and 7 days | Choices of this thesis, fixed before the final test |
| $r_j$, $\sigma_j^{\min}$, $\theta$ | Learned from other people |
| Whether the method finds real problems | **Open.** Tested on the TIHM alerts in step 16 |

The proofs show how the score behaves. They do not show that it is medically right.

The rules for blood oxygen, accelerometer and gyroscope are part of the design, but the available data cannot test them.

## Source

Royal College of Physicians, NEWS2: https://rcp.ac.uk/news-and-media/news-and-opinion/nhs-england-approves-use-of-national-early-warning-score-news-2-to-improve-detection-of-acutely-ill-patients
