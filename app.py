import streamlit as st
import numpy as np
import joblib

# ==========================
# LOAD FILES
# ==========================

model = joblib.load(
    "models/decision_tree_classifier.pkl"
)

encoders = joblib.load(
    "models/label_encoders.pkl"
)

# ==========================
# PAGE
# ==========================

st.set_page_config(
    page_title="Student Pass Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title(
    "🎓 Student Pass Prediction"
)

st.write(
    "Predict whether a student is likely to pass Mathematics."
)

# ==========================
# INPUTS
# ==========================

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        list(
            encoders["gender"].classes_
        )
    )

    race = st.selectbox(
        "Race/Ethnicity",
        list(
            encoders["race/ethnicity"].classes_
        )
    )

    education = st.selectbox(
        "Parental Education",
        list(
            encoders[
                "parental level of education"
            ].classes_
        )
    )

with col2:

    lunch = st.selectbox(
        "Lunch",
        list(
            encoders["lunch"].classes_
        )
    )

    prep = st.selectbox(
        "Test Preparation",
        list(
            encoders[
                "test preparation course"
            ].classes_
        )
    )

    reading = st.slider(
        "Reading Score",
        0,
        100,
        60
    )

    writing = st.slider(
        "Writing Score",
        0,
        100,
        60
    )

# ==========================
# PREDICT
# ==========================

if st.button(
    "Predict",
    use_container_width=True
):

    sample = np.array([[
        encoders["gender"].transform(
            [gender]
        )[0],

        encoders["race/ethnicity"].transform(
            [race]
        )[0],

        encoders[
            "parental level of education"
        ].transform(
            [education]
        )[0],

        encoders["lunch"].transform(
            [lunch]
        )[0],

        encoders[
            "test preparation course"
        ].transform(
            [prep]
        )[0],

        reading,
        writing
    ]])

    prediction = model.predict(
        sample
    )[0]

    probability = max(
        model.predict_proba(
            sample
        )[0]
    ) * 100

    if prediction == 1:

        st.success(
            f"✅ PASS ({probability:.2f}%)"
        )

    else:

        st.error(
            f"❌ FAIL ({probability:.2f}%)"
        )