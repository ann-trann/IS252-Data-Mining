import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def run_kmeans_clustering(filepath, n_clusters):
    try:
        df = pd.read_csv(filepath)
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_columns) < 2:
            raise ValueError(f"Need at least 2 numeric columns for clustering. Found: {numeric_columns}")
        
        X = df[numeric_columns[:2]]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df['Cluster'] = kmeans.fit_predict(X_scaled) + 1 
        
        colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow', 'pink', 'brown']
        plot_data = []
        for i in range(n_clusters):
            cluster_points = df[df['Cluster'] == i+1]
            plot_data.append({
                'x': cluster_points[numeric_columns[0]].tolist(),
                'y': cluster_points[numeric_columns[1]].tolist(),
                'mode': 'markers',
                'type': 'scatter',
                'name': f'Cluster {i+1}',
                'marker': {'size': 8, 'color': colors[i % len(colors)], 'opacity': 0.8}
            })
        
        centroids_scaled = kmeans.cluster_centers_
        centroids_original = scaler.inverse_transform(centroids_scaled)
        for i, centroid in enumerate(centroids_original):
            plot_data.append({
                'x': [centroid[0]],
                'y': [centroid[1]],
                'mode': 'markers',
                'type': 'scatter',
                'name': f'Centroid {i+1}',
                'marker': {'size': 12, 'color': colors[i % len(colors)], 'symbol': 'diamond', 'opacity': 1}
            })
        
        layout = {
            'title': f'K-means Clustering (n_clusters={n_clusters})',
            'xaxis': {'title': numeric_columns[0]},
            'yaxis': {'title': numeric_columns[1]},
            'width': 800,
            'height': 500,
            'margin': {'t': 50, 'b': 80, 'l': 50, 'r': 50},
            'autosize': True
        }

        centroids = scaler.inverse_transform(centroids_scaled)
        cluster_summary = [{'Cluster': i+1, 'Size': len(df[df['Cluster'] == i+1]), 
                            'Centroids': dict(zip(numeric_columns[:2], np.around(centroids[i], decimals=2)))} 
                           for i in range(n_clusters)]
        
        return {'plot_data': plot_data, 'plot_layout': layout, 'data': df.to_dict('records'), 
                'cluster_summary': cluster_summary, 'columns': list(df.columns), 'is_3d': False}
    
    except Exception as e:
        print(f"Error in clustering: {str(e)}")
        raise
