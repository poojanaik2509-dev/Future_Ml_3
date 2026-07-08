# Resume Screening & Ranking System

## Overview

The Resume Screening & Ranking System is a machine learning and Natural Language Processing (NLP) application that helps recruiters identify the most suitable candidates for a job role.

The user enters a Job Description, and the system compares it with multiple resumes to calculate how well each candidate matches the required skills. The candidates are then ranked based on their overall suitability.



## Features

- Resume text preprocessing
- Skill extraction from resumes and job descriptions
- Job description analysis
- TF-IDF vectorization
- Cosine similarity calculation
- Candidate ranking
- Skill gap identification
- Recommendation system
- Download ranked results as CSV
- Interactive Streamlit dashboard

---

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- NLTK
- Regular Expressions (Regex)

---

## Dataset

The project uses the Resume Dataset from Kaggle containing resumes from different job categories.

For deployment, a smaller version of the dataset is used to improve performance and meet GitHub upload limits.

---

## Project Workflow

### 1. Load Resume Dataset
The application loads resume data from the dataset.

### 2. Preprocess Resume Text
Resume text is cleaned by removing:
- URLs
- Email addresses
- Numbers
- Special characters
- Extra spaces

### 3. Extract Skills
Important technical skills are identified from both resumes and the job description.

### 4. Enter Job Description
The recruiter enters a Job Description in the Streamlit application.

### 5. Compare Resumes
The system converts both resumes and the Job Description into TF-IDF vectors and calculates Cosine Similarity.

### 6. Calculate Scores
Each candidate receives:
- Match Percentage
- Skill Match Percentage
- Overall Score
- Recommendation

### 7. Rank Candidates
Candidates are ranked based on their Overall Score.

### 8. Display Results
The application displays:
- Top ranked candidates
- Matched skills
- Missing skills
- Recommendation
- Candidate details

Users can also download the ranked results as a CSV file.


This project demonstrates how Machine Learning and Natural Language Processing can automate the resume screening process. It helps recruiters quickly identify suitable candidates, reduces manual effort, and improves the efficiency of the hiring process.
