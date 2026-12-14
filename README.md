# 🫀 ECG Heart Condition Detection (ANN + Streamlit)

**Artificial Neural Network-Based CVD Detection and Classification Using ECG Signal Image Analysis**

Upload a picture of an ECG (heart tracing) and the app tells you which of 4 heart conditions it most resembles, with a confidence score, a short explanation and a suggestion.

> ⚠️ **Important:** This is a student / educational project. It is **not a medical device** and **not a diagnosis**. Never use it to make health decisions. If you are worried about your heart, see a doctor.

---

## Table of Contents

1. [What is this project? (simple explanation)](#1-what-is-this-project)
2. [What can it detect?](#2-what-can-it-detect)
3. [How does it work? (step by step)](#3-how-does-it-work)
4. [What is inside the project folder?](#4-whats-inside-the-project-folder)
5. [Setup on your own computer](#5-setup-on-your-own-computer)
6. [The database (user login)](#6-the-database-user-login)
7. [Putting the app online (Streamlit Cloud)](#7-putting-the-app-online-streamlit-cloud)
8. [Troubleshooting common errors](#8-troubleshooting-common-errors)
9. [Limitations (please read)](#9-limitations-please-read)
10. [Glossary of terms](#10-glossary-of-terms)
11. [FAQ](#11-faq)

---

## 1. What is this project?

An **ECG (electrocardiogram)** is a wavy line that shows the electrical activity of the heart. Doctors read the shape of these waves to spot problems.

This project teaches a computer to look at an ECG **image** and guess which condition it shows.

Think of it like teaching a child to tell apples from oranges:

1. You show the child thousands of labelled pictures ("this is an apple, this is an orange"). This is **training**.
2. Later you show a new picture and the child guesses. This is **prediction**.

Here, instead of a child we use an **Artificial Neural Network (ANN)**, a type of computer program that learns patterns from examples. Instead of apples and oranges, we show it ECG images labelled with the heart condition.

The result is wrapped in a **website** (built with Streamlit) so anyone can log in, upload an image and see the answer.

---

## 2. What can it detect?

| Class | Plain-English meaning |
|---|---|
| **Normal** | The heart tracing looks healthy. |
| **Myocardial Infarction (MI)** | A heart attack. Part of the heart muscle is not getting blood. |
| **History of MI** | The person had a heart attack in the past; the tracing still shows signs of it. |
| **Abnormal Heartbeat** | The rhythm is irregular (too fast, too slow or uneven). |

---

## 3. How does it work?

Here is the journey of one image, from upload to answer.

```
 Upload image
      │
      ▼
 1. Clean the image  ──► make it grey, shrink to 128×128, scale pixel values to 0–1
      │
      ▼
 2. Turn it into numbers ──► 54 numbers that describe the image (the "features")
      │
      ▼
 3. Standardize the numbers ──► put them on the same scale the model learned from
      │
      ▼
 4. "Is this really an ECG?" check ──► reject photos of cats, selfies, documents...
      │
      ▼
 5. Neural network guesses ──► gives a probability for each of the 4 classes
      │
      ▼
 6. Show the highest one ──► label + confidence % + explanation + suggestion
```

### Step 1: Clean the image
Computers work with numbers, not pictures. We convert the image to **grayscale** (only light/dark, no colour), **resize** it to 128 × 128 pixels so every image is the same size, and **normalize** the pixel values from 0–255 down to 0–1.

### Step 2: Feature extraction (turning the image into 54 numbers)
A neural network cannot "see" like a human. We summarise each image with 54 numbers:

| Numbers | What they describe (simple terms) |
|---|---|
| **Mean** (1) | The average brightness of the image. |
| **Standard deviation** (1) | How much the brightness varies (contrast). |
| **Skewness** (1) | Whether the image is mostly dark with a few bright spots, or the reverse. |
| **Kurtosis** (1) | How "extreme" the bright and dark spots are compared to the average. |
| **FFT values** (50) | The image's pattern of repeating details. FFT (Fast Fourier Transform) breaks a signal into "how much of each frequency is present", like separating a musical chord into individual notes. |

The same file, `features.py`, is used for both training and prediction, so the two can never get out of sync.

### Step 3: Standardize
Some of those numbers are large and some are tiny. A **scaler** rescales them so none dominates. The scaler learned its settings from the training data and is saved in `model/scaler.joblib`.

### Step 4: The "is this really an ECG?" check
If someone uploads a photo of their dog, the model would still give an answer, because it has to pick one of 4 classes. That would be misleading. So we add a safety filter:

- During setup, `build_ecg_check.py` learns what the numbers of a *typical* ECG look like.
- For each upload, it measures how far the image is from "typical" using the **Mahalanobis distance** (a way to measure how unusual a point is, taking into account how the features normally vary together).
- If the image is too far away, the app says: *"This does not look like an ECG image."*

### Step 5: The neural network
The ANN has these layers:

```
54 inputs → 128 neurons → 64 neurons → 32 neurons → 4 outputs
```

- Each **neuron** is a small calculator. Layers of them together learn complex patterns.
- **Dropout (50%)** randomly switches off half the neurons during training. This stops the network from just memorising the training images (called *overfitting*).
- The last layer uses **softmax**, which turns raw scores into 4 percentages that add up to 100%.
- **Class weights** make sure rare classes are not ignored during training.
- **Early stopping** stops training automatically once the model stops improving.

### Step 6: Show the result
The class with the highest percentage is shown, plus a short explanation and suggestion.

---

## 4. What's inside the project folder?

```
your-project/
│
├── app.py                 The website (login, register, upload, results)
├── predict.py             Loads the trained model and makes a prediction
├── features.py            Turns an image into the 54 numbers (shared by training + prediction)
├── train_model.py         Teaches the neural network using the dataset
├── build_ecg_check.py     Builds the "is this an ECG?" filter (run once)
├── schema.sql             Creates the table that stores user accounts
├── requirements.txt       List of Python libraries to install
├── packages.txt           System library needed on Streamlit Cloud (libgl1)
├── README.md              This file
│
├── datasets/              ECG training images, one folder per class
│   ├── normal/
│   ├── mi/
│   ├── hmi/
│   └── abnormalheartbeat/
│
└── model/                 Created by the training scripts
    ├── ann_model.keras        the trained neural network
    ├── scaler.joblib          the number-rescaler
    ├── ecg_check.joblib       the "is this an ECG?" filter
    └── *.png                  charts (accuracy, loss, confusion matrix, ROC)
```

> The `datasets/` folder is only needed for **training**. To just *run* the app, you need the `model/` folder with its 3 files.

---

## 5. Setup on your own computer

### What you need first
- **Python 3.10 or 3.11** (recommended; TensorFlow works best here). Check with `python --version`.
- A **MySQL or TiDB database** for logins (see [section 6](#6-the-database-user-login)).
- The ECG image dataset (only if you want to retrain).

### Step by step

**1. Open a terminal in the project folder.**

**2. Create a virtual environment** (a private box for this project's libraries):
```bash
python -m venv venv
```
Activate it:
```bash
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux
```

**3. Install the libraries:**
```bash
pip install -r requirements.txt
```

**4. Set up the database** (see section 6).

**5. Train the model** (skip if the `model/` folder already has the 3 files):
```bash
python train_model.py
```
This prints the test accuracy and saves the model and charts in `model/`.

**6. Build the ECG filter** (run once, right after training):
```bash
python build_ecg_check.py
```

**7. Start the app:**
```bash
streamlit run app.py
```
Your browser opens at **http://localhost:8501**.

### How to use the app
1. Open the **Register** tab and create an account.
2. Open the **Login** tab and log in.
3. Click **Browse files** and choose an ECG image (`.jpg`, `.jpeg` or `.png`).
4. Click **Analyze**.
5. Read the result, confidence, reason and suggestion.

---

## 6. The database (user login)

The app stores user accounts (username, email, **hashed** password) in a MySQL-compatible database. Passwords are never saved as plain text; they are scrambled with a one-way hash, so even the database owner cannot read them.

The database stores **only accounts**. It does not store ECG images or results.

### Create the table
Run the contents of `schema.sql` once:

```sql
CREATE DATABASE IF NOT EXISTS ecg_users;
USE ecg_users;
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(100) NOT NULL,
    email VARCHAR(150) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL
);
```

### Tell the app how to connect
The app reads connection details from **Streamlit secrets**.

- **Local computer:** create the file `.streamlit/secrets.toml`
- **Streamlit Cloud:** Manage app → Settings → Secrets

```toml
[mysql]
host = "your-database-host"
port = 3306
user = "your-username"
password = "your-password"
database = "ecg_users"
```

If no secrets exist, the app tries a MySQL server on your own computer (`localhost`).

> 🔒 **Never upload `secrets.toml` or real passwords to GitHub.** Add `.streamlit/secrets.toml` to your `.gitignore` file.

### Using TiDB Cloud (free online database)
TiDB is MySQL-compatible, so this app works with it.

1. Sign up at **tidbcloud.com** and create a free **Starter** cluster.
2. Click **Connect**, generate a password and **copy it immediately** (it is shown once).
3. Open **SQL Editor** and run the `schema.sql` contents.
4. Put the details in secrets. Two things differ from normal MySQL:
   - The port is **4000**.
   - The username has a prefix, like `2abcDEF.root`.

```toml
[mysql]
host = "gateway01.<region>.prod.aws.tidbcloud.com"
port = 4000
user = "<prefix>.root"
password = "your-tidb-password"
database = "ecg_users"
```

A secure (SSL) connection is turned on automatically when a host is set.

**Check it works:** register in the app, then run `SELECT * FROM ecg_users.users;` in TiDB. Your new user should appear with a long scrambled password.

---

## 7. Putting the app online (Streamlit Cloud)

1. **Put the project on GitHub.** Include the `model/` folder (the 3 files) so the online app can load them.
2. **Check `requirements.txt`.** It must use `opencv-python-headless` (**not** `opencv-python`) and include `certifi`:
   ```
   streamlit
   pymysql
   opencv-python-headless
   numpy
   scipy
   scikit-learn
   tensorflow
   joblib
   werkzeug
   pandas
   matplotlib
   certifi
   ```
3. **Add `packages.txt`** in the same folder as `requirements.txt`, containing one line:
   ```
   libgl1
   ```
4. Go to **share.streamlit.io**, click **New app**, choose your repo, branch and `app.py`.
5. In **Advanced settings**, choose **Python 3.11** and paste your database secrets.
6. Click **Deploy**. After any change, use **Manage app → ⋮ → Reboot app**.

---

## 8. Troubleshooting common errors

First rule: **on Streamlit Cloud the error shown on screen is hidden for security.** Click **Manage app** (bottom-right) to read the real error in the logs.

| What you see | Why it happens | How to fix it |
|---|---|---|
| `ImportError` at `import cv2` | The normal OpenCV needs graphics libraries that servers do not have. Or both OpenCV versions are installed together. | Use only `opencv-python-headless` in `requirements.txt`, add `packages.txt` with `libgl1`, push, then reboot. |
| `libGL.so.1: cannot open shared object file` | Missing system library. | Add `packages.txt` with `libgl1` (or `libgl1-mesa-glx` on older images). |
| `numpy.core.multiarray failed to import` | NumPy 2 clashes with an older OpenCV. | Use `numpy<2`. |
| `FileNotFoundError: ... ann_model.keras` | Model files were not uploaded to GitHub. | Commit the `model/` folder; check `.gitignore` is not excluding it. |
| Error loading `.keras` model | TensorFlow version differs from the one used for training. | Pin the same TensorFlow version, and use Python 3.11. |
| `Database error: Access denied` | Wrong username or password. | For TiDB, include the prefix in the username; regenerate the password. |
| `Database error: Can't connect` | Wrong host or port. | TiDB uses port **4000**. Re-copy the host. |
| `Table 'users' doesn't exist` | `schema.sql` was not run. | Run it in your database. |
| "This does not look like an ECG image" | The image failed the ECG check. | Upload a clear ECG image. If real ECGs are rejected, rebuild the check with a larger `MARGIN` in `build_ecg_check.py`. |

---

## 9. Limitations (please read)

Being honest about what this project **cannot** do:

1. **Not a medical tool.** It is a learning project. Do not rely on it for health decisions.
2. **Simple features.** The model looks at overall image statistics, not the real shape of heart waves (such as Q waves, ST segment or P waves). So the "Reason" text in the app is a *general description of the class*, not something the model actually measured in your image.
3. **Accuracy may look better than it is.** One patient can have 12 images (one per lead). If images from the same patient land in both training and testing, the score is inflated. A patient-wise split would give a more honest number.
4. **Confidence ≠ correctness.** A "95% confident" answer can still be wrong.
5. **Image quality matters.** Photos taken at an angle, with shadows, or of a different ECG format may give poor results.
6. **Only 4 classes.** Any condition outside those four will be forced into one of them.

---

## 10. Glossary of terms

| Term | Simple meaning |
|---|---|
| **ECG** | A recording of the heart's electrical activity as a wavy line. |
| **CVD** | Cardiovascular disease: diseases of the heart and blood vessels. |
| **MI** | Myocardial infarction, i.e. a heart attack. |
| **ANN** | Artificial Neural Network: a program that learns patterns from examples. |
| **Training** | Showing the network many labelled examples so it learns. |
| **Prediction** | Asking the trained network to guess on a new example. |
| **Feature** | A number that describes something about the input. |
| **FFT** | A maths tool that finds the repeating patterns inside a signal. |
| **Scaler** | A tool that puts all numbers on a similar scale. |
| **Dropout** | Randomly switching off neurons while training to avoid memorising. |
| **Overfitting** | When a model memorises training data and fails on new data. |
| **Softmax** | Converts the network's scores into percentages that sum to 100. |
| **Confidence** | The percentage the model gives to its top answer. |
| **Streamlit** | A Python tool for building web apps quickly. |
| **Hash** | A one-way scramble of a password, so the real one cannot be read. |
| **TiDB** | An online database compatible with MySQL. |
| **Secrets** | A private settings place for passwords and keys. |

---

## 11. FAQ

**Do I need to know machine learning to run it?**
No. Follow section 5 step by step.

**Can I use my own dataset?**
Yes. Put images in folders named like `normal`, `mi`, `hmi`, `abnormalheartbeat` inside `datasets/`, then run `train_model.py` and `build_ecg_check.py` again.

**Do I need to retrain every time?**
No. Train once. The saved files in `model/` are reused every time the app starts.

**Where are the uploaded ECG images stored?**
Nowhere. Each image is saved to a temporary file only while it is analysed, then deleted.

**Can I run it without a database?**
Not as written, because login needs one. A free TiDB Cloud cluster is the easiest option.

**How do I make the model more accurate?**
Use better features (for example, extract the actual waveform and measure peaks and intervals), split data by patient, add more images, or use a CNN that learns directly from the image.

---

## Tech stack

Python · Streamlit · TensorFlow/Keras · scikit-learn · OpenCV · SciPy · NumPy · Pandas · Matplotlib · PyMySQL · MySQL / TiDB Cloud
