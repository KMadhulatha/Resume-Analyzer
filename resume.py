import streamlit as st
import docx2txt
import pdfplumber
import re
import matplotlib.pyplot as plt
from io import BytesIO
from fpdf import FPDF
import warnings
import matplotlib as mpl
from collections import Counter
import numpy as np
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Suppress warnings and font issues
# ----------------------------
warnings.filterwarnings("ignore")
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide")

# ----------------------------
# Expanded Job Roles & Keywords
# ----------------------------
job_keywords = {
    "Data Scientist": {
        "Programming": ["python", "r", "java", "sql", "sas"],
        "Frameworks": ["pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras"],
        "Soft Skills": ["communication", "teamwork", "problem solving", "analytical thinking"]
    },
    "Web Developer": {
        "Programming": ["html", "css", "javascript", "python", "php", "java", "typescript"],
        "Frameworks": ["react", "django", "flask", "nodejs", "angular", "vuejs"],
        "Soft Skills": ["creativity", "adaptability", "collaboration", "problem solving"]
    },
    "AI Engineer": {
        "Programming": ["python", "java", "c++", "r"],
        "Frameworks": ["tensorflow", "pytorch", "keras", "opencv", "scikit-learn"],
        "Soft Skills": ["research", "critical thinking", "innovation", "problem solving"]
    },
    "Mobile App Developer": {
        "Programming": ["java", "kotlin", "swift", "flutter", "dart", "react native"],
        "Frameworks": ["android", "ios", "flutter", "react native"],
        "Soft Skills": ["problem solving", "teamwork", "adaptability", "creativity"]
    },
    "Cybersecurity Analyst": {
        "Programming": ["python", "c", "c++", "bash", "powershell"],
        "Frameworks": ["wireshark", "nmap", "metasploit", "splunk", "kali linux"],
        "Soft Skills": ["attention to detail", "analytical thinking", "communication", "problem solving"]
    },
    "DevOps Engineer": {
        "Programming": ["python", "bash", "go"],
        "Frameworks": ["docker", "kubernetes", "jenkins", "ansible", "terraform", "gitlab-ci"],
        "Soft Skills": ["teamwork", "problem solving", "time management", "adaptability"]
    },
    "Cloud Engineer": {
        "Programming": ["python", "java", "bash", "go"],
        "Frameworks": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform"],
        "Soft Skills": ["analytical thinking", "communication", "adaptability", "problem solving"]
    },
    "Machine Learning Engineer": {
        "Programming": ["python", "java", "r", "scala"],
        "Frameworks": ["tensorflow", "pytorch", "scikit-learn", "keras", "spark mllib"],
        "Soft Skills": ["problem solving", "research", "critical thinking", "innovation"]
    },
    "UI/UX Designer": {
        "Programming": ["html", "css", "javascript"],
        "Frameworks": ["figma", "adobe xd", "sketch", "photoshop", "illustrator"],
        "Soft Skills": ["creativity", "communication", "user empathy", "problem solving"]
    },
    "Business Analyst": {
        "Programming": ["sql", "excel", "python", "r"],
        "Frameworks": ["tableau", "power bi", "sas", "qlikview"],
        "Soft Skills": ["analytical thinking", "communication", "problem solving", "adaptability"]
    },
    "Full Stack Developer": {
        "Programming": ["html", "css", "javascript", "python", "java", "php", "c#"],
        "Frameworks": ["react", "angular", "vuejs", "django", "flask", "spring"],
        "Soft Skills": ["problem solving", "teamwork", "adaptability", "creativity"]
    }
}

# ----------------------------
# Action Verbs Database
# ----------------------------
power_verbs = [
    "achieved", "improved", "developed", "designed", "implemented", "managed", 
    "led", "created", "increased", "reduced", "optimized", "built", "launched",
    "established", "streamlined", "coordinated", "executed", "delivered", "initiated",
    "enhanced", "resolved", "analyzed", "automated", "collaborated", "spearheaded"
]

# ----------------------------
# Helper Functions
# ----------------------------
def extract_text_from_pdf(uploaded_file):
    """Extract text from PDF file"""
    text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
    return text

def extract_text_from_docx(uploaded_file):
    """Extract text from DOCX file"""
    try:
        return docx2txt.process(uploaded_file)
    except Exception as e:
        st.error(f"Error reading DOCX: {str(e)}")
        return ""

def preprocess_text(text):
    """Clean and normalize text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    return text

def ats_checks(text):
    """Check ATS compliance"""
    issues = []
    if not re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text):
        issues.append("FAIL: Missing Email Address")
    if not re.search(r"\b\d{10}\b", text):
        issues.append("FAIL: Missing Phone Number (10 digits)")
    if "experience" not in text:
        issues.append("FAIL: No 'Experience' section")
    if "education" not in text:
        issues.append("FAIL: No 'Education' section")
    return issues if issues else ["PASS: ATS Friendly Resume"]

def extract_years_of_experience(text):
    """Extract years of experience from resume"""
    patterns = [
        r'(\d+)\+?\s*years?\s*of\s*experience',
        r'experience\s*:?\s*(\d+)\+?\s*years?',
        r'(\d+)\+?\s*yrs\s*experience'
    ]
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return int(match.group(1))
    return None

def extract_education_level(text):
    """Extract highest education level"""
    text_lower = text.lower()
    if any(word in text_lower for word in ["phd", "ph.d", "doctorate"]):
        return "PhD"
    elif any(word in text_lower for word in ["master", "m.s", "m.tech", "mba", "m.b.a"]):
        return "Master's"
    elif any(word in text_lower for word in ["bachelor", "b.s", "b.tech", "b.e", "b.a"]):
        return "Bachelor's"
    elif any(word in text_lower for word in ["diploma", "associate"]):
        return "Diploma"
    return "Not Specified"

def count_action_verbs(text):
    """Count power/action verbs in resume"""
    text_lower = text.lower()
    found_verbs = [verb for verb in power_verbs if verb in text_lower]
    return len(found_verbs), found_verbs

def extract_certifications(text):
    """Extract certifications from resume"""
    cert_patterns = [
        r'certifications?:?\s*([^\n]+)',
        r'certified\s+([a-zA-Z\s]+?)(?:\(|,|\.|$)',
    ]
    certifications = []
    for pattern in cert_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        certifications.extend(matches)
    return list(set(certifications))[:5] if certifications else []

def analyze_resume_length(text):
    """Analyze resume length and provide feedback"""
    word_count = len(text.split())
    if word_count < 300:
        return "Too Short", word_count, "Your resume is too brief. Aim for 400-800 words."
    elif word_count > 1000:
        return "Too Long", word_count, "Your resume is too lengthy. Consider condensing to 400-800 words."
    else:
        return "Optimal", word_count, "Your resume length is appropriate."

def keyword_density_analysis(resume_text, keywords_dict):
    """Analyze keyword density and frequency"""
    all_keywords = [skill for skills in keywords_dict.values() for skill in skills]
    resume_lower = resume_text.lower()
    
    keyword_freq = {}
    for keyword in all_keywords:
        count = resume_lower.count(keyword)
        if count > 0:
            keyword_freq[keyword] = count
    
    return dict(sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)[:10])

def generate_improvement_suggestions(score, missing_skills, ats_results, action_verb_count, resume_length_status):
    """Generate personalized improvement suggestions"""
    suggestions = []
    
    if score < 50:
        suggestions.append("LOW MATCH: Add more relevant skills and keywords from the job description")
    elif score < 70:
        suggestions.append("MODERATE MATCH: Include additional relevant skills to improve your score")
    else:
        suggestions.append("STRONG MATCH: Your resume aligns well with the job requirements")
    
    if len(missing_skills) > 5:
        suggestions.append(f"Focus on acquiring these critical skills: {', '.join(missing_skills[:5])}")
    
    if action_verb_count < 10:
        suggestions.append("Use more action verbs (achieved, developed, led, etc.) to strengthen your descriptions")
    
    if any("FAIL" in result for result in ats_results):
        suggestions.append("Fix ATS compliance issues to ensure your resume passes automated screening")
    
    if resume_length_status == "Too Short":
        suggestions.append("Expand your resume with more details about your achievements and responsibilities")
    elif resume_length_status == "Too Long":
        suggestions.append("Condense your resume by removing less relevant information")
    
    return suggestions

def compare_with_job_market(job_role, found_skills):
    """Compare resume skills with market demands"""
    all_required = [skill for skills in job_keywords.get(job_role, {}).values() for skill in skills]
    coverage = (len(found_skills) / len(all_required) * 100) if all_required else 0
    
    if coverage >= 80:
        return "Excellent", "You have most of the in-demand skills for this role"
    elif coverage >= 60:
        return "Good", "You have a solid skill set but could benefit from additional skills"
    elif coverage >= 40:
        return "Fair", "Consider developing more skills to be competitive in this role"
    else:
        return "Needs Improvement", "Significant skill gap exists for this role"

def clean_text_for_pdf(text):
    """Remove special characters that can't be encoded in Latin-1"""
    replacements = {
        '\u2013': '-', '\u2014': '-', '\u2018': "'", '\u2019': "'",
        '\u201c': '"', '\u201d': '"', '\u2022': '*', '\u2026': '...',
        '\u00a0': ' ', '\u2122': 'TM', '\u00ae': '(R)', '\u00a9': '(C)',
        '\u00b0': ' deg', '\u2192': '->', '\u2190': '<-',
        '\u00d7': 'x', '\u00f7': '/',
    }
    
    for unicode_char, ascii_char in replacements.items():
        text = text.replace(unicode_char, ascii_char)
    
    return text.encode('latin-1', 'ignore').decode('latin-1')

def generate_pdf_report(job_role, score, found_skills, missing_skills, ats_results, 
                       years_exp, education, action_verbs_count, certifications, 
                       word_count, suggestions):
    """Enhanced PDF report with all new features"""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Resume Analyzer Report", ln=True, align='C')
    pdf.ln(5)

    # Basic Info
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt=clean_text_for_pdf(f"Job Role: {job_role}"), ln=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(200, 10, txt=f"Resume Match Score: {score:.2f}%", ln=True)
    pdf.cell(200, 10, txt=f"Word Count: {word_count}", ln=True)
    pdf.cell(200, 10, txt=f"Years of Experience: {years_exp if years_exp else 'Not specified'}", ln=True)
    pdf.cell(200, 10, txt=clean_text_for_pdf(f"Education Level: {education}"), ln=True)
    pdf.cell(200, 10, txt=f"Action Verbs Count: {action_verbs_count}", ln=True)
    pdf.ln(5)

    # Certifications
    if certifications:
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(200, 10, txt="Certifications Found:", ln=True)
        pdf.set_font("Arial", size=10)
        clean_certs = [clean_text_for_pdf(cert) for cert in certifications[:5]]
        pdf.multi_cell(0, 8, ", ".join(clean_certs))
        pdf.ln(3)

    # Skills
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(200, 10, txt="Found Skills:", ln=True)
    pdf.set_font("Arial", size=10)
    clean_found = [clean_text_for_pdf(skill) for skill in found_skills[:20]]
    pdf.multi_cell(0, 8, ", ".join(clean_found) if clean_found else "None")
    pdf.ln(3)

    pdf.set_font("Arial", 'B', 11)
    pdf.cell(200, 10, txt="Missing Skills:", ln=True)
    pdf.set_font("Arial", size=10)
    clean_missing = [clean_text_for_pdf(skill) for skill in missing_skills[:20]]
    pdf.multi_cell(0, 8, ", ".join(clean_missing) if clean_missing else "None")
    pdf.ln(3)

    # ATS Results
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(200, 10, txt="ATS Check Results:", ln=True)
    pdf.set_font("Arial", size=10)
    clean_ats = [clean_text_for_pdf(result) for result in ats_results]
    pdf.multi_cell(0, 8, "\n".join(clean_ats))
    pdf.ln(3)

    # Suggestions
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(200, 10, txt="Improvement Suggestions:", ln=True)
    pdf.set_font("Arial", size=10)
    for suggestion in suggestions:
        clean_suggestion = clean_text_for_pdf(suggestion)
        pdf.multi_cell(0, 8, f"- {clean_suggestion}")
    
    pdf_bytes = pdf.output(dest='S').encode('latin1')
    pdf_output = BytesIO(pdf_bytes)
    pdf_output.seek(0)
    return pdf_output

# ----------------------------
# Sidebar Navigation
# ----------------------------
with st.sidebar:
    st.markdown("### 📄 Resume Analyzer ")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["🏠 Home", "📊 Analyze Resume", "📚 How It Works", "ℹ About"],
        label_visibility="visible"
    )
    
    st.markdown("---")
    
    if page == "📊 Analyze Resume":
        st.header("⚙ Settings")
        show_detailed_analysis = st.checkbox("Detailed Analysis", value=True)
        show_keyword_frequency = st.checkbox("Keyword Frequency", value=True)
        show_suggestions = st.checkbox("Improvement Tips", value=True)
        show_visualizations = st.checkbox("Visual Charts", value=True)
    else:
        show_detailed_analysis = True
        show_keyword_frequency = True
        show_suggestions = True
        show_visualizations = True
    
    st.markdown("---")
    
    st.subheader("🔗 Resources")
    st.markdown("- [Resume Tips](https://www.indeed.com/career-advice/resumes-cover-letters)")
    st.markdown("- [ATS Guide](https://www.jobscan.co/blog/ats-resume/)")
    st.markdown("- [LinkedIn](https://www.linkedin.com/)")
    
    st.markdown("---")
    st.caption("v2.0 | Made with ❤")

# ----------------------------
# Main Content
# ----------------------------

if page == "🏠 Home":
    st.title("📄 Welcome to Resume Analyzer")
    st.write("### Your AI-Powered Career Companion")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("#### 🎯 Smart Analysis\nAI-powered resume matching with real-time feedback")
    
    with col2:
        st.info("#### 📊 Detailed Insights\nComprehensive skill gap analysis and metrics")
    
    with col3:
        st.info("#### 💡 Actionable Tips\nPersonalized improvement suggestions")
    
    st.markdown("---")
    
    st.subheader("🚀 Getting Started")
    st.write("""
    1. *Navigate* to 'Analyze Resume' from the sidebar
    2. *Upload* your resume (PDF or DOCX format)
    3. *Select* your target job role
    4. *Review* comprehensive analysis and insights
    5. *Download* detailed PDF report
    """)
    
    st.markdown("---")
    
    st.subheader("✨ Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        *Analysis Features:*
        - ✅ ATS Compliance Check
        - 📊 Match Score Calculation
        - 🔍 Skill Gap Analysis
        - 📝 Keyword Optimization
        - 💪 Action Verb Detection
        - 🎓 Education Level Detection
        """)
    
    with col2:
        st.markdown("""
        *Advanced Features:*
        - 📈 Visual Analytics
        - 🏆 Certification Tracking
        - 💼 Experience Extraction
        - 🎯 Market Comparison
        - 💡 Smart Suggestions
        - 📥 Export Reports (PDF/JSON)
        """)
    
    st.success("👉 Click on 'Analyze Resume' in the sidebar to get started!")

elif page == "📚 How It Works":
    st.title("📚 How It Works")
    st.write("### Understanding the Resume Analysis Process")
    
    st.markdown("---")
    
    st.subheader("🔄 Analysis Workflow")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Step 1", "Step 2", "Step 3", "Step 4"])
    
    with tab1:
        st.markdown("### 📤 Upload & Extract")
        st.write("""
        - Upload your resume in PDF or DOCX format
        - Our system extracts and processes the text
        - Cleans and normalizes the content for analysis
        """)
        st.code("Supported Formats: PDF, DOCX", language="text")
    
    with tab2:
        st.markdown("### 🔍 Analyze & Compare")
        st.write("""
        - Compares resume against job role requirements
        - Uses TF-IDF vectorization for semantic matching
        - Identifies present and missing skills
        - Checks ATS compliance standards
        """)
        st.code("Technology: Machine Learning (Scikit-learn)", language="text")
    
    with tab3:
        st.markdown("### 📊 Score & Visualize")
        st.write("""
        - Calculates match score using cosine similarity
        - Generates visual charts and graphs
        - Provides category-wise skill breakdown
        - Shows keyword frequency analysis
        """)
        st.code("Visualization: Matplotlib Charts", language="text")
    
    with tab4:
        st.markdown("### 💡 Suggest & Export")
        st.write("""
        - Generates personalized improvement suggestions
        - Creates actionable short/medium/long-term plans
        - Exports comprehensive PDF reports
        - Provides JSON data for further analysis
        """)
        st.code("Export: PDF & JSON formats", language="text")
    
    st.markdown("---")
    
    st.subheader("🎯 Scoring System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.error("#### 0-50%\n*Needs Work*\nSignificant skill gaps exist")
    
    with col2:
        st.warning("#### 50-70%\n*Good Match*\nSolid foundation, some improvements needed")
    
    with col3:
        st.success("#### 70-100%\n*Excellent*\nStrong alignment with requirements")

elif page == "ℹ About":
    st.title("ℹ About Resume Analyzer ")
    
    st.write("""
    ### Your Intelligent Career Companion
    
    Resume Analyzer is an advanced AI-powered tool designed to help job seekers 
    optimize their resumes for better job prospects. Our system analyzes your resume 
    against industry standards and provides actionable insights for improvement.
    """)
    
    st.markdown("---")
    
    st.subheader("🎯 Our Mission")
    st.write("""
    To empower job seekers with data-driven insights that help them stand out in 
    competitive job markets. We believe everyone deserves a fair chance to showcase 
    their skills effectively.
    """)
    
    st.markdown("---")
    
    st.subheader("🔧 Technology Stack")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        *Core Technologies:*
        - Python 3.x
        - Streamlit Framework
        - Scikit-learn (ML)
        - TF-IDF Vectorization
        """)
    
    with col2:
        st.markdown("""
        *Libraries Used:*
        - PDFPlumber (PDF parsing)
        - python-docx (DOCX parsing)
        - Matplotlib (Visualizations)
        - FPDF (Report generation)
        """)
    
    st.markdown("---")
    
    st.subheader("📊 Supported Job Roles")
    st.write("We currently support analysis for the following roles:")
    
    roles_col1, roles_col2, roles_col3 = st.columns(3)
    
    with roles_col1:
        st.markdown("""
        - Data Scientist
        - Web Developer
        - AI Engineer
        - Mobile App Developer
        """)
    
    with roles_col2:
        st.markdown("""
        - Cybersecurity Analyst
        - DevOps Engineer
        - Cloud Engineer
        - ML Engineer
        """)
    
    with roles_col3:
        st.markdown("""
        - UI/UX Designer
        - Business Analyst
        - Full Stack Developer
        - Custom Roles
        """)
    
    st.markdown("---")
    
    st.subheader("📞 Contact & Support")
    st.write("For questions, feedback, or support:")
    st.write("📧 Email: dk5222618@gmail.com")
    
    st.info("💡 *Tip:* This tool is designed to assist, not replace, professional resume review services.")

else:  # Analyze Resume page
    st.title("📄 Resume Analyzer")
    st.write("Upload your resume and get comprehensive analysis with AI-powered insights.")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader("Upload Resume (PDF/DOCX)", type=["pdf", "docx"])

    with col2:
        job_role = st.selectbox("Select Job Role", list(job_keywords.keys()) + ["Custom Job Description"])

    custom_keywords = {}
    if job_role == "Custom Job Description":
        jd_text = st.text_area("Paste Job Description Here", height=150)
        if jd_text:
            jd_text_clean = preprocess_text(jd_text)
            words = list(set(jd_text_clean.split()))
            custom_keywords = {"Custom": words}

    if uploaded_file:
        # Extract resume text
        with st.spinner("Analyzing your resume..."):
            if uploaded_file.type == "application/pdf":
                resume_text = extract_text_from_pdf(uploaded_file)
            else:
                resume_text = extract_text_from_docx(uploaded_file)

            if not resume_text:
                st.error("Could not extract text from the file. Please try another file.")
                st.stop()

            resume_text_clean = preprocess_text(resume_text)

            # Determine keywords
            keywords_dict = custom_keywords if job_role == "Custom Job Description" else job_keywords[job_role]

            # Skill matching
            found_skills, missing_skills = [], []
            for category, skills in keywords_dict.items():
                for skill in skills:
                    if skill in resume_text_clean:
                        found_skills.append(skill)
                    else:
                        missing_skills.append(skill)

            # TF-IDF similarity score
            jd_text_full = " ".join([skill for cat in keywords_dict.values() for skill in cat])
            vectorizer = TfidfVectorizer()
            vectors = vectorizer.fit_transform([resume_text_clean, jd_text_full])
            score = cosine_similarity(vectors[0], vectors[1])[0][0] * 100

            # ATS checks
            ats_results = ats_checks(resume_text_clean)

            # NEW FEATURE EXTRACTIONS
            years_exp = extract_years_of_experience(resume_text)
            education_level = extract_education_level(resume_text)
            action_verb_count, found_action_verbs = count_action_verbs(resume_text)
            certifications = extract_certifications(resume_text)
            length_status, word_count, length_feedback = analyze_resume_length(resume_text)
            keyword_freq = keyword_density_analysis(resume_text_clean, keywords_dict)
            market_rating, market_feedback = compare_with_job_market(job_role, found_skills)
            suggestions = generate_improvement_suggestions(score, missing_skills, ats_results, 
                                                        action_verb_count, length_status)

        # Display results in organized tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🔍 Skills Analysis", "📈 Visualizations", 
                                                "💡 Suggestions", "📥 Export"])

        with tab1:
            st.header("Resume Analysis Overview")
            
            # Score display with color coding
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Match Score", f"{score:.1f}%", 
                        delta="Strong" if score >= 70 else "Needs Work" if score >= 50 else "Weak")
            with col2:
                st.metric("Word Count", word_count, 
                        delta=length_status)
            with col3:
                st.metric("Action Verbs", action_verb_count,
                        delta="Good" if action_verb_count >= 15 else "Low")
            with col4:
                st.metric("Market Rating", market_rating)
            
            st.write("---")
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📋 Profile Summary")
                st.write(f"*Experience:* {years_exp if years_exp else 'Not specified'} years")
                st.write(f"*Education:* {education_level}")
                st.write(f"*Resume Length:* {length_feedback}")
                st.write(f"*Market Fit:* {market_feedback}")
                
            with col2:
                st.subheader("🏆 Certifications")
                if certifications:
                    for cert in certifications[:5]:
                        st.write(f"✓ {cert}")
                else:
                    st.info("No certifications detected")

        with tab2:
            st.header("Skills Analysis")
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("✅ Found Skills")
                if found_skills:
                    for skill in found_skills[:20]:
                        st.write(f"• {skill}")
                    if len(found_skills) > 20:
                        st.info(f"+ {len(found_skills) - 20} more skills")
                else:
                    st.warning("No matching skills found")
            
            with col2:
                st.subheader("❌ Missing Skills")
                if missing_skills:
                    for skill in missing_skills[:20]:
                        st.write(f"• {skill}")
                    if len(missing_skills) > 20:
                        st.info(f"+ {len(missing_skills) - 20} more skills")
                else:
                    st.success("All required skills present!")
            
            if show_keyword_frequency and keyword_freq:
                st.subheader("🔥 Top Keyword Frequency")
                freq_df = {"Keyword": list(keyword_freq.keys()), "Count": list(keyword_freq.values())}
                st.bar_chart(freq_df, x="Keyword", y="Count")
            
            st.subheader("📝 ATS Compliance Check")
            for result in ats_results:
                if "PASS" in result:
                    st.success(result)
                else:
                    st.error(result)
            
            if show_detailed_analysis:
                st.subheader("💪 Action Verbs Used")
                if found_action_verbs:
                    st.write(", ".join(found_action_verbs[:15]))
                else:
                    st.warning("No strong action verbs detected. Consider adding more!")

        with tab3:
            if show_visualizations:
                st.header("Visual Analysis")
                
                # Pie chart for skills
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Skills Distribution")
                    labels = ['Found Skills', 'Missing Skills']
                    sizes = [len(found_skills), len(missing_skills)]
                    if sum(sizes) > 0:
                        fig1, ax1 = plt.subplots(figsize=(8, 6))
                        colors = ['#4CAF50', '#FF5252']
                        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
                        ax1.axis('equal')
                        st.pyplot(fig1)
                        plt.close(fig1)
                
                with col2:
                    st.subheader("Score Gauge")
                    fig_gauge, ax_gauge = plt.subplots(figsize=(8, 6))
                    
                    # Create gauge chart
                    score_normalized = score / 100
                    colors_gauge = ['#FF5252', '#FFC107', '#4CAF50']
                    boundaries = [0, 0.5, 0.7, 1.0]
                    
                    for i in range(len(boundaries)-1):
                        theta = np.linspace(np.pi, 2*np.pi, 100)
                        r = np.ones(100)
                        theta_section = theta[(theta >= np.pi + boundaries[i]*np.pi) & 
                                            (theta <= np.pi + boundaries[i+1]*np.pi)]
                        ax_gauge.fill_between(theta_section, 0, 1, color=colors_gauge[i], alpha=0.3)
                    
                    # Add needle
                    angle = np.pi + score_normalized * np.pi
                    ax_gauge.plot([0, np.cos(angle)], [0, np.sin(angle)], 'k-', linewidth=3)
                    ax_gauge.plot(0, 0, 'ko', markersize=10)
                    
                    ax_gauge.set_ylim(0, 1.1)
                    ax_gauge.set_xlim(-1.1, 1.1)
                    ax_gauge.axis('off')
                    ax_gauge.text(0, -0.3, f'{score:.1f}%', ha='center', fontsize=20, fontweight='bold')
                    st.pyplot(fig_gauge)
                    plt.close(fig_gauge)
                
                # Category-wise analysis
                st.subheader("Category-wise Skill Analysis")
                categories = list(keywords_dict.keys())
                cat_found = [sum(1 for skill in keywords_dict[cat] if skill in found_skills) for cat in categories]
                cat_missing = [sum(1 for skill in keywords_dict[cat] if skill in missing_skills) for cat in categories]

                fig2, ax2 = plt.subplots(figsize=(12, 6))
                x = np.arange(len(categories))
                width = 0.35
                ax2.bar(x - width/2, cat_found, width, label="Found", color='#4CAF50')
                ax2.bar(x + width/2, cat_missing, width, label="Missing", color='#FF5252')
                ax2.set_ylabel('Skill Count', fontsize=12)
                ax2.set_title('Category-wise Skill Distribution', fontsize=14)
                ax2.set_xticks(x)
                ax2.set_xticklabels(categories, rotation=45, ha='right')
                ax2.legend()
                ax2.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)
            else:
                st.info("Enable 'Visual Charts' in the sidebar to see visualizations")

        with tab4:
            if show_suggestions:
                st.header("💡 Personalized Improvement Suggestions")
                
                for i, suggestion in enumerate(suggestions, 1):
                    st.info(f"{i}.** {suggestion}")
                
                st.subheader("🎯 Action Plan")
                
                with st.expander("📅 Short-term (1-2 weeks)", expanded=True):
                    st.write("• Fix all ATS compliance issues")
                    st.write("• Add missing critical skills you already possess")
                    st.write("• Incorporate more action verbs in descriptions")
                    st.write("• Update contact information if missing")
                
                with st.expander("📅 Medium-term (1-2 months)", expanded=False):
                    if missing_skills:
                        st.write(f"• Acquire top 3 missing skills: {', '.join(missing_skills[:3])}")
                    st.write("• Get relevant certifications")
                    st.write("• Optimize resume length and content")
                    st.write("• Add quantifiable achievements with metrics")
                
                with st.expander("📅 Long-term (3-6 months)", expanded=False):
                    st.write("• Build comprehensive skill portfolio")
                    st.write("• Gain hands-on experience with missing technologies")
                    st.write("• Network and get industry insights")
                    st.write("• Work on personal projects to showcase skills")
            else:
                st.info("Enable 'Improvement Tips' in the sidebar to see suggestions")

        with tab5:
            st.header("📥 Export Your Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📄 PDF Report")
                st.write("Download a comprehensive PDF report with all analysis results.")
                
                try:
                    pdf_file = generate_pdf_report(
                        job_role, score, found_skills, missing_skills, ats_results,
                        years_exp, education_level, action_verb_count, certifications,
                        word_count, suggestions
                    )
                    
                    st.download_button(
                        label="📄 Download PDF Report",
                        data=pdf_file,
                        file_name=f"resume_analysis_{job_role.replace(' ', '_')}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Error generating PDF: {str(e)}")
            
            with col2:
                st.subheader("💾 JSON Data Export")
                st.write("Export raw analysis data in JSON format for further processing.")
                
                analysis_data = {
                    "job_role": job_role,
                    "match_score": round(score, 2),
                    "word_count": word_count,
                    "years_experience": years_exp,
                    "education_level": education_level,
                    "action_verbs_count": action_verb_count,
                    "certifications": certifications,
                    "found_skills": found_skills,
                    "missing_skills": missing_skills,
                    "ats_results": ats_results,
                    "suggestions": suggestions,
                    "market_rating": market_rating,
                    "market_feedback": market_feedback
                }
                
                json_data = json.dumps(analysis_data, indent=2)
                
                st.download_button(
                    label="💾 Download JSON Data",
                    data=json_data,
                    file_name=f"resume_data_{job_role.replace(' ', '_')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
            st.markdown("---")
            
            # Summary statistics
            st.subheader("📊 Analysis Summary")
            
            summary_col1, summary_col2, summary_col3 = st.columns(3)
            
            with summary_col1:
                st.metric("Total Skills Analyzed", len(found_skills) + len(missing_skills))
                st.metric("Skills Match Rate", f"{(len(found_skills)/(len(found_skills)+len(missing_skills))*100):.1f}%")
            
            with summary_col2:
                st.metric("ATS Compliance", "PASS" if all("PASS" in r for r in ats_results) else "FAIL")
                st.metric("Resume Quality", "Good" if score >= 70 else "Needs Work")
            
            with summary_col3:
                st.metric("Keyword Density", len(keyword_freq))
                st.metric("Action Verbs", action_verb_count)

    else:
        # Landing page with instructions
        st.info("👆 Upload your resume to get started!")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🎯 Core Features")
            st.write("✓ ATS Compliance Check")
            st.write("✓ Skill Gap Analysis")
            st.write("✓ Keyword Optimization")
            st.write("✓ Action Verb Detection")
        
        with col2:
            st.subheader("📊 Analytics")
            st.write("✓ Match Score Calculation")
            st.write("✓ Visual Charts & Graphs")
            st.write("✓ Category-wise Analysis")
            st.write("✓ Market Comparison")
        
        with col3:
            st.subheader("💡 Smart Insights")
            st.write("✓ Personalized Suggestions")
            st.write("✓ Improvement Action Plan")
            st.write("✓ Experience Extraction")
            st.write("✓ Certification Detection")
        
        st.markdown("---")
        
        # Sample analysis preview
        st.subheader("📋 Sample Analysis Preview")
        
        with st.expander("See what you'll get"):
            st.write("""
            *After uploading your resume, you'll receive:*
            
            1. *Comprehensive Match Score* - How well your resume matches the job role
            2. *Detailed Skills Breakdown* - Found vs. Missing skills categorized by type
            3. *ATS Compliance Report* - Whether your resume will pass automated screening
            4. *Visual Analytics* - Charts showing your skill distribution and match rate
            5. *Personalized Suggestions* - Specific recommendations to improve your resume
            6. *Action Plan* - Short, medium, and long-term steps for improvement
            7. *Downloadable Reports* - PDF and JSON exports for your records
            
            All powered by AI and machine learning algorithms! 🚀
            """)
        
        st.markdown("---")
        
        # Tips section
        st.subheader("💡 Quick Tips for Better Results")
        
        tip_col1, tip_col2 = st.columns(2)
        
        with tip_col1:
            st.markdown("""
            *Before Uploading:*
            - Ensure your resume is in PDF or DOCX format
            - Include contact information (email, phone)
            - Have clear sections (Experience, Education, Skills)
            - Use standard fonts and formatting
            """)
        
        with tip_col2:
            st.markdown("""
            *For Best Analysis:*
            - Select the most relevant job role
            - Or use "Custom Job Description" for specific roles
            - Ensure your resume is well-formatted
            - Include all relevant skills and experience
            """)
        
        st.success("Ready to optimize your resume? Upload it above! 🎯")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; padding: 20px;'>
        <p><strong>Resume Analyzer v2.0</strong></p>
        <p>Empowering job seekers with AI-powered insights | Built with Streamlit</p>
        <p>© 2024 Resume Analyzer. All rights reserved.</p>
    </div>
    """,
    unsafe_allow_html=True
)
