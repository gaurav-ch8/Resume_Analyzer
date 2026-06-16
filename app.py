import streamlit as st
import pandas as pd
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Analyzer")

uploaded_file = st.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

job_description = st.text_area(
    "Paste Job Description"
)

def extract_text(pdf_file):

    reader = PdfReader(pdf_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text

    return text

if uploaded_file and job_description:

    resume_text = extract_text(uploaded_file)

    skills_db = pd.read_csv("data/skills.csv")

    skills_found = []

    for skill in skills_db["skill"]:

        if skill.lower() in resume_text.lower():

            skills_found.append(skill)

    docs = [
        resume_text,
        job_description
    ]

    tfidf = TfidfVectorizer()

    matrix = tfidf.fit_transform(docs)

    score = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )[0][0]

    score = round(score * 100, 2)

    st.subheader("ATS Score")

    st.metric(
        "Match %",
        f"{score}%"
    )

    st.subheader("Skills Found")

    st.write(skills_found)