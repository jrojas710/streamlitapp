import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import model as md # Juan: Importamos las funciones de model.py

st.set_page_config(page_title="Unsupervised Models App", layout="wide")
st.title("Activity: Streamlit Unsupervised Models App")

# Juan: DATA INPUT
file = st.file_uploader("Upload a CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file)
    st.subheader("1. Dataset Preview")
    st.dataframe(df.head())

    # Juan: FEATURE SELECTION
    st.sidebar.header("Feature Selection")
    feature_mode = st.sidebar.radio("Select feature mode:", ["Manual Selection", "PCA Reduction"])
    
    all_columns = df.columns.tolist()
    selected_features = st.multiselect("Select features to use:", all_columns, default=all_columns[:2])

    if len(selected_features) < 2:
        st.warning("⚠️ Please select at least 2 features to continue.")
        st.stop()

    # Juan: Preprocesamiento (Escalado y Codificación)
    X = md.preprocessing(df, selected_features)

    # Juan: Aplicar PCA si se seleccionó ese modo
    if feature_mode == "PCA Reduction":
        n_components = st.sidebar.slider("Number of PCA components", 2, len(selected_features), 2)
        X = md.apply_pca(X, n_components)
        st.info(f"Reducción PCA aplicada: {n_components} componentes.")

    # Juan: MODEL SELECTION & HYPERPARAMETERS
    st.sidebar.header("Model Selection")
    algos = ["K-Means", "DBSCAN", "Hierarchical Clustering"]
    if md.KMEDOIDS_INSTALLED: algos.insert(1, "K-Medoids")
    
    algo = st.sidebar.selectbox("Select a clustering algorithm:", algos)

    params = {}
    if algo == "K-Means":
        params['n_clusters'] = st.sidebar.slider("n_clusters", 2, 10, 3)
    elif algo == "K-Medoids":
        params['n_clusters'] = st.sidebar.slider("n_clusters", 2, 10, 3)
        params['metric'] = st.sidebar.selectbox("metric", ["euclidean", "manhattan"])
    elif algo == "DBSCAN":
        params['eps'] = st.sidebar.number_input("eps (epsilon)", 0.1, 10.0, 0.5)
        params['min_samples'] = st.sidebar.number_input("min_samples", 1, 50, 5)
    elif algo == "Hierarchical Clustering":
        params['n_clusters'] = st.sidebar.slider("n_clusters", 2, 10, 3)
        params['linkage'] = st.sidebar.selectbox("linkage", ["ward", "complete", "single"])

    # Juan: EJECUCIÓN DEL MODELO
    with st.spinner('Calculating clusters...'):
        clustering_model, labels = md.clustering(X, algo, params)
    
    if labels is not None:
        df["Cluster"] = labels # Juan: Añadimos etiquetas al dataset original

        # Juan: OUTPUT & EVALUATION
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("2. Evaluation Metrics")
            sil, db = md.evaluate_model(X, labels)
            if sil is not None:
                st.metric("Silhouette Score", f"{sil:.4f}")
                st.metric("Davies-Bouldin Index", f"{db:.4f}")
            else:
                st.write("No se pueden calcular métricas (un solo cluster detectado).")

        # Juan: VISUALIZATION
        with col2:
            st.subheader("3. Visualization")
            # Si hay > 2 dimensiones, usamos PCA de 2 para graficar
            X_plot = X if X.shape[1] == 2 else md.apply_pca(X, 2)
            
            fig, ax = plt.subplots()
            scatter = ax.scatter(X_plot.iloc[:, 0], X_plot.iloc[:, 1], c=labels, cmap='viridis', alpha=0.7)
            ax.set_xlabel(X_plot.columns[0])
            ax.set_ylabel(X_plot.columns[1])
            plt.colorbar(scatter, label="Cluster ID")
            st.pyplot(fig)

        st.subheader("4. Final Clustered Dataset")
        st.dataframe(df)
    else:
        st.error(clustering_model) # Juan: Muestra el error de K-Medoids si no está instalado

else:
    st.info("Hola, sube el csv")