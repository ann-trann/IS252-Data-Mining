import numpy as np
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import pandas as pd
import math

# Tính khoảng cách Euclidean giữa hai vector
def euclidean(x, w):
    return math.sqrt(sum((xi - wi) ** 2 for xi, wi in zip(x, w)))

# Thuật toán gom cụm Kohonen Self-Organizing Map
def run_kohonen_clustering(data_path, epochs=10, learning_rate=0.1, num_neurons=3):
    df = pd.read_csv(data_path)
    
    point_ids = []
    first_column = df.columns[0]
    point_ids = df[first_column].tolist()
    df = df.drop(first_column, axis=1)
    
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df = df[numeric_cols]
    
    data = df.values.tolist()
    
    dimension = len(data[0])
    
    min_values = [min(data[i][j] for i in range(len(data))) for j in range(dimension)]
    max_values = [max(data[i][j] for i in range(len(data))) for j in range(dimension)]
    weights = []
    for i in range(num_neurons):
        w = [np.random.uniform(min_values[j], max_values[j]) for j in range(dimension)]
        weights.append(w)
        
    learning_process = []
    
    learning_process.append(f"======== TRỌNG SỐ BAN ĐẦU ========\n" + "\n".join([f"w{i+1} = {['{:.2f}'.format(v) for v in w]}" for i, w in enumerate(weights)]))
    for epoch in range(epochs):
        epoch_info = f"\n======== Epoch {epoch+1}/{epochs} ========"
        
        for idx, x in enumerate(data):
            distances = [euclidean(x, w) for w in weights]
            winner_idx = distances.index(min(distances))
            
            point_name = f"Điểm {idx+1}"
            if point_ids and idx < len(point_ids):
                point_name = point_ids[idx]
                
            epoch_info += f"\n{point_name} gần nhất với vector w{winner_idx+1} (khoảng cách: {distances[winner_idx]:.2f})"
            
            for i in range(dimension):
                weights[winner_idx][i] += learning_rate * (x[i] - weights[winner_idx][i])
        
        learning_process.append(epoch_info)
        
    cluster_results = []
    final_clusters = []
    result_info = "======== KẾT QUẢ GOM CỤM CUỐI CÙNG ========"
    for idx, x in enumerate(data):
        distances = [euclidean(x, w) for w in weights]
        winner_idx = distances.index(min(distances))
        final_clusters.append(winner_idx)
        
        point_name = f"Điểm {idx+1}"
        if point_ids and idx < len(point_ids):
            point_name = point_ids[idx]
            
        result_info += f"\n{point_name} thuộc cụm {winner_idx+1}"
          
        coordinates = ', '.join([f'{val:.2f}' for val in x])
        cluster_results.append({
            'point_id': point_name,
            'coordinates': f'({coordinates})',
            'cluster': f'Cụm {winner_idx+1}'
        })
    learning_process.append(result_info)
    
    final_weights = "======== TRỌNG SỐ CUỐI CÙNG ========"
    for i, w in enumerate(weights):
        final_weights += f"\nw{i+1} = {['{:.2f}'.format(v) for v in w]}"
    
    learning_process.append(final_weights)
    
    plt.figure(figsize=(10, 8))
    
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan']
    markers = ['o', 's', '^', 'D', 'p', '*']
    
    if dimension >= 2:
        dim1, dim2 = 0, 1        
        for idx, point in enumerate(data):
            cluster = final_clusters[idx]
            plt.scatter(
                point[dim1], 
                point[dim2], 
                color=colors[cluster % len(colors)], 
                marker=markers[cluster % len(markers)], 
                s=100,
                label=f'Cụm {cluster+1}' if idx == final_clusters.index(cluster) else ""
            )
            
            point_label = f'Đ{idx+1}'
            if point_ids and idx < len(point_ids):
                point_label = point_ids[idx]
                
            plt.text(point[dim1]+0.1, point[dim2]+0.1, point_label, fontsize=9)
        
        for i, w in enumerate(weights):
            plt.scatter(
                w[dim1], 
                w[dim2], 
                color=colors[i % len(colors)], 
                marker='X', 
                s=150, 
                edgecolor='black', 
                label=f'Trọng tâm w{i+1}'
            )
        
        cols = list(df.columns)
        plt.xlabel(cols[dim1])
        plt.ylabel(cols[dim2])
        plt.title('Kohonen Self-Organizing Map')
        plt.grid(True)
        
        handles, labels = plt.gca().get_legend_handles_labels()
        unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
        plt.legend(*zip(*unique))
    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plot_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return {
        'plot': plot_base64,
        'cluster_results': cluster_results,
        'learning_process': learning_process
    }