# AI Resume Screening and Job Recommendation System

## About the Project

The AI Resume Screening and Job Recommendation System is a web-based application designed to simplify the recruitment process using Artificial Intelligence and Machine Learning.

It analyzes candidate resumes, extracts skills, compares them with job descriptions, calculates ATS match scores, identifies matching and missing skills, and recommends suitable job roles.

## Features

- Resume Analysis: Extracts relevant information and skills from resumes.
- ATS Match Score: Calculates how closely a candidate's resume matches a job description.
- Skill Matching: Identifies matching skills and missing required skills.
- Job Recommendations: Suggests suitable job roles based on candidate skills.
- Match Analysis: Provides insights into candidate strengths and areas for improvement.

## Technologies Used

**Frontend**
- HTML
- CSS
- JavaScript

**Backend**
- Python
- FastAPI

**AI / Machine Learning**
- Resume parsing
- Skill extraction
- Skill matching
- Job recommendation

## Project Structure

```text
AI-Resume-Job-Recommender/
│
├── backend/
│   └── app/
│       ├── api/
│       │   └── endpoints/
│       ├── core/
│       ├── data/
│       ├── db/
│       ├── schemas/
│       └── main.py
│
├── frontend/
│   ├── css/
│   ├── js/
│   └── index.html
│
├── docs/
├── tests/
├── requirements.txt
├── pytest.ini
├── start_project.bat
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Resume-Job-Recommender.git
```

### 2. Open the Project Folder

```bash
cd AI-Resume-Job-Recommender
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Start the Backend

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 7. Start the Frontend

Open another terminal:

```bash
cd frontend
python -m http.server 3000
```

### 8. Open the Application

Visit:

```text
http://127.0.0.1:3000
```

Backend API:

```text
http://127.0.0.1:8000
```

## Future Improvements

- Improve resume skill extraction.
- Support additional resume formats.
- Enhance job recommendation accuracy.
- Add user authentication.
- Improve the ATS analysis dashboard.

## Author

Paravasthu Vishnu Kasi

B.Tech – Computer Science and Engineering (AI & ML)
