import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

try:
    from sklearn_extra.cluster import KMedoids
    KMEDOIDS_INSTALLED = True
except ImportError:
    KMEDOIDS_INSTALLED = False

def preprocessing(df, features):
    X = df[features].copy()
    
    # Juan: Codificar variables categóricas (Slide 94)
    categorical = X.select_dtypes(include=['object']).columns
    if len(categorical) > 0:
        encoder = LabelEncoder()
        for col in categorical:
            X[col] = encoder.fit_transform(X[col].astype(str))
            
    # Juan: Escalar variables numéricas (Slide 94)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return pd.DataFrame(X_scaled, columns=features)

def apply_pca(X, n_components):
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    cols = [f"PC{i+1}" for i in range(n_components)]
    return pd.DataFrame(X_pca, columns=cols)

def clustering(X, algorithm, params):
    if algorithm == "K-Means":
        model = KMeans(n_clusters=params['n_clusters'], random_state=42)
    elif algorithm == "K-Medoids":
        if KMEDOIDS_INSTALLED:
            model = KMedoids(n_clusters=params['n_clusters'], metric=params['metric'], random_state=42)
        else:
            return None, "Error: scikit-learn-extra no está instalado."
    elif algorithm == "DBSCAN":
        model = DBSCAN(eps=params['eps'], min_samples=params['min_samples'])
    elif algorithm == "Hierarchical Clustering":
        model = AgglomerativeClustering(n_clusters=params['n_clusters'], linkage=params['linkage'])
    
    labels = model.fit_predict(X)
    return model, labels

def evaluate_model(X, labels):
    # Juan: Solo evaluamos si hay más de 1 cluster y no son todos ruido (-1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    if n_clusters > 1:
        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        return sil, db
    return None, None