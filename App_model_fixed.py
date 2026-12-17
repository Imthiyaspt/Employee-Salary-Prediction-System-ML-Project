import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os


st.set_page_config(
    page_title="Employee Salary Prediction System",
    page_icon="💼",
    layout="wide"
)


MODEL_PATH = "employee_salary_model.pkl"

@st.cache_resource
def load_model():
    with open(MODEL_PATH,"rb") as file:
        model =pickle.load(file)
    return model


st.title("💼 Employee Salary Prediction System")
st.markdown(
    """
    ### Predict an employee's salary using Machine Learning
    Enter the employee details below and the trained Linear Regression
    model will estimate the expected salary.
    """
)

st.divider()


if not os.path.exists(MODEL_PATH):
    st.error(
        "❌ Model file not found!\n\n"
        "Make sure `employee_salary_model.pkl` is in the same "
        "folder as `app.py`."
    )
    st.stop()

model = load_model()


st.subheader("👤 Employee Information")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30,
        step=1
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    department = st.selectbox(
        "Department",
        [
            "Engineering",
            "Sales",
            "HR",
            "Finance",
            "Marketing",
            "Product"
        ]
    )

with col2:

    job_title = st.text_input(
        "Job Title",
        value="Employee Job Title"
    )

    experience = st.number_input(
        "Experience Years",
        min_value=0,
        max_value=50,
        value=5,
        step=1
    )

    education = st.selectbox(
        "Education Level",
        [
            "Bachelor",
            "Master",
            "PhD"
        ]
    )


st.divider()


if st.button(
    "💰 Predict Salary",
    type="primary",
    use_container_width=True
):

    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Department": [department],
        "Job_Title": [job_title],
        "Experience_Years": [experience],
        "Education_Level": [education]
    })

    try:

        prediction = model.predict(input_data)[0]

        st.success("Salary prediction successfully completed!")

        st.metric(
            label="Predicted Annual Salary",
            value=f"₹ {prediction:,.2f}"
        )

        st.subheader("📋 Employee Details")

        display_data = input_data.copy()

        display_data["Predicted Salary"] = prediction

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )

        st.info(
            "Please make sure the input categories match the categories "
            "used while training the model."
        )



st.divider()

with st.expander("ℹ️ About this system"):

    st.write(
        """
        This application uses a Machine Learning pipeline to predict
        employee salaries.

        **Model:** Linear Regression

        **Input Features:**
        - Age
        - Gender
        - Department
        - Job Title
        - Experience Years
        - Education Level


        The complete preprocessing pipeline and trained model are stored
        in `employee_salary_model.pkl`.
        """
    )