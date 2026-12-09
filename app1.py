import streamlit as st
import matplotlib.pyplot as plt
import pickle
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report


dataset = load_wine()

dt = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

st.set_page_config(
    page_title="Wine Classification",
    page_icon="🍷",

    layout="wide"
)

with open("wine_model.pkl", "rb") as f:
    model = pickle.load(f)

x=dataset.data
y=dataset.target

xtrain,xtest,ytrain,ytest=train_test_split(
    x,y,test_size=0.2,random_state=42
)

yhat=model.predict(xtest)


st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section:",
    ["Home", "Dataset", "Model Evaluation", "Prediction"]
)


if page == "Home":

    st.title("🍷 Wine Classification Dashboard")

    st.subheader("Machine Learning Prediction System")

    st.write(
        "This application uses a Random Forest model "
        "to classify wine samples based on their chemical features."
    )

    st.image(
        "wine.jpg",
        caption="Wine Classification Project",
        width=500
    )

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Total Samples",
            value=dt.shape[0]
        )

    with col2:
        st.metric(
            label="Total Features",
            value=dt.shape[1]
        )

    with col3:
        st.metric(
            label="Total Classes",
            value=len(dataset.target_names)
        )


elif page == "Dataset":

    st.title("Wine Dataset")

    st.subheader("About the Dataset")

    st.write("""
    The Wine Dataset is a classification dataset
    available in Scikit-learn.

    It contains 178 samples, 13 features,
    and 3 different wine classes.
    """)

    st.subheader("Dataset Preview")

    st.dataframe(dt)

    st.subheader("Dataset Structure")
    st.write("Dataset Shape")
    st.write(dt.shape)

    st.write("Column Names:")
    st.write(dt.columns.tolist())

    st.write("Dataset Types:")
    st.write(dt.dtypes)

    st.subheader("Statistical Summary")
    st.write(dt.describe())

    st.subheader("Missing Values")
    st.write(dt.isnull().sum())

    st.subheader("Class Distribution")
    clsas_counts=pd.Series(dataset.target).value_counts().sort_index()

    class_distribution=pd.Series(
        clsas_counts.values,
        index=dataset.target_names
    )

    st.bar_chart(class_distribution)
    st.subheader("Alcohol Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(dt["alcohol"], bins=15, edgecolor="black")

    ax.set_xlabel("Alcohol")
    ax.set_ylabel("Frequency")
    ax.set_title("Alcohol Feature Distribution")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

elif page == "Model Evaluation":

    st.title("Model Evaluation")

    st.write("Model Performance Analysis")

    
    accuracy = accuracy_score(ytest, yhat)

    st.metric(
        label="Model Accuracy",
        value=f"{accuracy * 100:.2f}%"
    )

    
    cm = confusion_matrix(ytest, yhat)

    st.subheader("Confusion Matrix")

    st.write(cm)

    
    fig, ax = plt.subplots(figsize=(5, 4))

    heatmap = ax.imshow(cm, cmap="Blues")

    
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center",
                fontsize=12
            )

    
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])

    ax.set_xticklabels(dataset.target_names, fontsize=9)
    ax.set_yticklabels(dataset.target_names, fontsize=9)

    
    ax.set_xlabel("Predicted Label", labelpad=10)
    ax.set_ylabel("True Label", labelpad=10)

    ax.set_title("Confusion Matrix")

    # Colorbar
    fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    st.subheader("Classification Report")

    report=classification_report(
        ytest,yhat,target_names=dataset.target_names
    )
    st.text(report)
elif page == "Prediction":

    st.title("🍷 Wine Prediction")

    st.write(
        "Enter the chemical features of wine "
        "to predict its class using our trained model."
    )

    st.divider()

    st.subheader("Wine Chemical Features")

    col1, col2 = st.columns(2)

    with col1:

        alcohol = st.number_input(
            "Alcohol",
            min_value=0.0,
            max_value=20.0,
            value=12.0
        )

        malic_acid = st.number_input(
            "Malic Acid",
            min_value=0.0,
            value=2.0
        )

        ash = st.number_input(
            "Ash",
            min_value=0.0,
            value=2.0
        )

        flavanoids = st.number_input(
            "Flavanoids",
            min_value=0.0,
            value=2.0
        )

        nonflavanoid_phenols = st.number_input(
            "Nonflavanoid Phenols",
            min_value=0.0,
            value=0.3
        )

        proanthocyanins = st.number_input(
            "Proanthocyanins",
            min_value=0.0,
            value=1.5
        )

        color_intensity = st.number_input(
            "Color Intensity",
            min_value=0.0,
            value=5.0
        )

    with col2:

        alcalinity_of_ash = st.number_input(
            "Alcalinity of Ash",
            min_value=0.0,
            value=19.0
        )

        magnesium = st.number_input(
            "Magnesium",
            min_value=0.0,
            value=100.0
        )

        total_phenols = st.number_input(
            "Total Phenols",
            min_value=0.0,
            value=2.0
        )

        hue = st.number_input(
            "Hue",
            min_value=0.0,
            value=1.0
        )

        od280_od315 = st.number_input(
            "OD280/OD315",
            min_value=0.0,
            value=3.0
        )

        proline = st.number_input(
            "Proline",
            min_value=0.0,
            value=1000.0
        )

    st.divider()

    if st.button("Predict"):

        input_data = [[
            alcohol,
            malic_acid,
            ash,
            alcalinity_of_ash,
            magnesium,
            total_phenols,
            flavanoids,
            nonflavanoid_phenols,
            proanthocyanins,
            color_intensity,
            hue,
            od280_od315,
            proline
        ]]

        prediction = model.predict(input_data)

        predicted_class = dataset.target_names[prediction[0]]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
            label="Predicted Class",
            value=predicted_class
        )

        with col2:
            st.metric(
            label="Class Number",
            value=int(prediction[0])
        )

        st.success("Prediction completed successfully!")