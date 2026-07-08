import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

skill_aliases = {
    "python": ["python"],
    "sql": ["sql", "mysql", "postgresql"],
    "machine learning": ["machine learning", "ml"],
    "artificial intelligence": ["artificial intelligence", "ai"],
    "scikit learn": ["scikit learn", "scikit-learn", "sklearn"],
    "nodejs": ["nodejs", "node.js"],
    "power bi": ["power bi", "powerbi"],
}


def clean_resume(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = " ".join(text.split())
    return text


def extract_skills(text):
    found_skills = []
    cleaned_text = clean_resume(text)

    for skill, aliases in skill_aliases.items():
        for alias in aliases:
            if alias in cleaned_text:
                found_skills.append(skill)
                break

    return found_skills


def recommendation(score):
    if score >= 75:
        return "Highly Recommended"
    elif score >= 60:
        return "Recommended"
    elif score >= 40:
        return "Consider"
    else:
        return "Not Recommended"


def recommendation_badge(recommendation_text):
    if recommendation_text == "Highly Recommended":
        return "🟢 Highly Recommended"
    if recommendation_text == "Recommended":
        return "🔵 Recommended"
    if recommendation_text == "Consider":
        return "🟡 Consider"
    return "🔴 Not Recommended"


def matched_skills(candidate, jd_skills):
    return sorted(set(candidate) & set(jd_skills))


def missing_skills(candidate, jd_skills):
    return sorted(set(jd_skills) - set(candidate))


@st.cache_data
def load_resume_data():
    candidate_paths = [
        "data/Resume.csv",
        "archive (3)/Resume/Resume.csv",
        "Resume.csv",
        "ranked_candidates.csv",
    ]
    for path in candidate_paths:
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
            return df
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        "No resume data file found. Place Resume.csv in a data folder or provide one of: data/Resume.csv, archive (3)/Resume/Resume.csv, Resume.csv, ranked_candidates.csv"
    )


def apply_theme(theme):
    if theme == "Dark":
        css = """
        <style>
            .stApp, .css-18e3th9, .css-1v3fvcr {
                background: #0f172a !important;
                color: #f8fafc !important;
            }
            .stSidebar {
                background: #111827 !important;
                color: #f8fafc !important;
            }
            .stButton>button {
                background: linear-gradient(90deg, #2563eb 0%, #4f46e5 100%) !important;
                color: white !important;
            }
            .stDataFrame table {
                color: #e2e8f0 !important;
            }
        </style>
        """
    else:
        css = """
        <style>
            .stApp, .css-18e3th9, .css-1v3fvcr {
                background: #ffffff !important;
                color: #0f172a !important;
            }
            .stSidebar {
                background: #f8fafc !important;
                color: #0f172a !important;
            }
            .stButton>button {
                background: linear-gradient(90deg, #2563eb 0%, #4f46e5 100%) !important;
                color: white !important;
            }
        </style>
        """
    st.markdown(css, unsafe_allow_html=True)


st.set_page_config(page_title="Resume Screening System", layout="wide")

theme = st.sidebar.selectbox("Theme", ["Light", "Dark"], index=1)
apply_theme(theme)

st.title("Resume Screening System")
st.markdown(
    """
A professional candidate ranking dashboard for resume screening. Paste your job description and compare it against candidate resumes using TF-IDF similarity and skill matching.
"""
)

with st.sidebar:
    st.header("Instructions")
    st.write("1. Paste the job description.")
    st.write("2. Click **Rank Candidates**.")
    st.write("3. Review the top ranked candidates and skill match details.")
    st.write("4. Download the ranked results as CSV.")

st.subheader("Job Description Input")
with st.form(key="job_form"):
    job_description = st.text_area(
        "Paste a Job Description",
        height=250,
        placeholder="Example: Python, SQL, machine learning, and Power BI",
    )
    rank_button = st.form_submit_button("Rank Candidates")

if rank_button:
    if not job_description.strip():
        st.warning("Please enter a job description before ranking candidates.")
    else:
        df = load_resume_data().copy()

        if "Resume_str" in df.columns:
            resume_column = "Resume_str"
        elif "Resume" in df.columns:
            resume_column = "Resume"
        else:
            raise ValueError("The resume data file must contain a Resume_str or Resume column.")

        df["Clean_Resume"] = df[resume_column].apply(clean_resume)

        if "Skills" not in df.columns:
            df["Skills"] = df["Clean_Resume"].apply(extract_skills)

        clean_jd = clean_resume(job_description)

        jd_skills = extract_skills(clean_jd)

        vectorizer = TfidfVectorizer()
        documents = df["Clean_Resume"].tolist() + [clean_jd]
        tfidf = vectorizer.fit_transform(documents)

        resume_vectors = tfidf[:-1]
        jd_vector = tfidf[-1]
        scores = cosine_similarity(resume_vectors, jd_vector)

        df["Match %"] = (scores.flatten() * 100).round(2)
        df["Matched Skills"] = df["Skills"].apply(lambda skills: matched_skills(skills, jd_skills))
        df["Missing Skills"] = df["Skills"].apply(lambda skills: missing_skills(skills, jd_skills))

        jd_skills_count = len(jd_skills)
        df["Skill Match %"] = df["Matched Skills"].apply(
            lambda skills: round(len(skills) / jd_skills_count * 100, 2) if jd_skills_count else 0.0
        )
        df["Overall Score"] = (
            df["Match %"] * 0.5 + df["Skill Match %"] * 0.5
        ).round(2)
        df["Recommendation"] = df["Overall Score"].apply(recommendation)
        df["Recommendation Badge"] = df["Recommendation"].apply(recommendation_badge)

        ranked_df = df.sort_values(by=["Overall Score", "Skill Match %", "Match %"], ascending=False).reset_index(drop=True)

        st.markdown("---")
        st.subheader(" Summary")
        summary_cols = st.columns(3)
        summary_cols[0].metric("Candidates", len(ranked_df))
        summary_cols[1].metric("Top Overall Score", f"{ranked_df['Overall Score'].max():.2f}")
        summary_cols[2].metric("Job Skills Found", len(jd_skills))

        if jd_skills:
            st.markdown(f"**Extracted Job Skills:** {', '.join(jd_skills)}")
        else:
            st.info("No explicit skills were detected in the job description. Ranking is based on resume similarity only.")

        st.markdown("---")
        left_column, right_column = st.columns([2, 1])

        with left_column:
            st.subheader(" Top 10 Ranked Candidates")
            display_columns = [
                "Category",
                "Match %",
                "Skill Match %",
                "Overall Score",
                "Recommendation Badge",
                "Matched Skills",
                "Missing Skills",
            ]
            available_columns = [col for col in display_columns if col in ranked_df.columns]
            st.dataframe(ranked_df[available_columns].head(10), use_container_width=True)

        with right_column:
            st.subheader("🔍 Candidate Details")
            if not ranked_df.empty:
                selected_index = st.selectbox(
                    "Select a candidate",
                    ranked_df.index,
                    format_func=lambda i: f"{ranked_df.loc[i, 'Category']} — Overall Score {ranked_df.loc[i, 'Overall Score']:.2f}",
                )
                candidate = ranked_df.loc[selected_index]
                excluded_columns = {
                    "Clean_Resume",
                    "Resume_str",
                    "Resume",
                    "Resume_html",
                    "Tokens",
                }
                detail_columns = [col for col in candidate.index if col not in excluded_columns]
                detail_data = candidate[detail_columns].to_dict()
                st.write(detail_data)
            else:
                st.info("No candidates available to display.")

        csv_data = ranked_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Ranked Candidates",
            csv_data,
            "ranked_candidates.csv",
            "text/csv",
        )
