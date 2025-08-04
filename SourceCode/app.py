import os
from flask import Flask, render_template, request, jsonify
import pandas as pd
from algorithms.association_rules import run_association_rules
from algorithms.reduct import perform_rough_set_analysis
from algorithms.naive_bayes import predict_naive_bayes
from algorithms.decision_tree import run_decision_tree_analysis
from algorithms.kmeans import run_kmeans_clustering
from algorithms.kohonen import run_kohonen_clustering
from algorithms.correlation_analysis import analyze_correlation


app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

#============================ Routes ============================#
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/correlation_analysis')
def pre_processing_page():
    return render_template('correlation_analysis.html')

@app.route('/association-rules')
def association_rules_page():
    return render_template('association_rules.html')

@app.route('/reduct')
def reduct_page():
    return render_template('reduct.html')

@app.route('/naive-bayes')
def naive_bayes_page():
    return render_template('naive_bayes.html')

@app.route('/decision-tree')
def decision_tree_page():
    return render_template('decision_tree.html')

@app.route('/k-means')
def kmeans_page():
    return render_template('kmeans.html')

@app.route('/kohonen')
def kohonen_page():
    return render_template('kohonen.html')



#============================ Upload File ============================#
@app.route('/upload', methods=['POST'])
def upload_data():
    if 'file' not in request.files:
        return jsonify({"error": "Không có file được tải lên"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Không có file được chọn"}), 400
    
    try:
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        
        try:
            df = pd.read_csv(filepath)
        except Exception:
            try:
                df = pd.read_csv(filepath, header=None)
            except Exception:
                df = pd.read_csv(filepath, sep=r'\s+')
        
        if df.empty:
            return jsonify({"error": "File rỗng hoặc không thể đọc"}), 400 
        df.columns = [str(col).strip().replace(' ', '_').replace('-', '_').replace('\t', '_') for col in df.columns]
        
        original_columns = list(df.columns)
        
        records = []
        for _, row in df.iterrows():
            row_dict = {}
            for col in original_columns:
                row_dict[col] = str(row[col]) if pd.notna(row[col]) else ''
            records.append(row_dict)
        
        return jsonify({
            "data": records,
            "columns": original_columns,
            "filepath": filepath 
        })
    
    except Exception as e:
        return jsonify({"error": f"Lỗi xử lý file: {str(e)}"}), 500



#============================ Preprocess Data ============================#
@app.route('/run-correlation-analysis', methods=['POST'])
def correlation_analysis():
    try:
        data = request.json
        if not data or 'filepath' not in data:
            return jsonify({"error": "Missing required filepath"}), 400
        
        df = pd.read_csv(data['filepath'])
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
        if len(numeric_cols) < 2:
            return jsonify({"error": "Cần ít nhất 2 cột số để phân tích tương quan"}), 400
            
        x_col = numeric_cols[0]
        y_col = numeric_cols[1]
        
        plot_base64, detailed_stats, stats_df = analyze_correlation(data['filepath'], x_col, y_col)
        
        return jsonify({
            "success": True,
            "plot": plot_base64,
            "detailed_stats": detailed_stats,
            "stats": stats_df.to_dict('records'),
            "x_col": x_col,
            "y_col": y_col
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500



#============================ Association Rules ============================#
@app.route('/run-association-rules', methods=['POST'])
def run_association_rules_route():
    try:
        data = request.json
        
        if not data or 'filepath' not in data:
            return jsonify({"error": "Missing required filepath"}), 400
        
        df = pd.read_csv(data['filepath'])
        
        min_support = data.get('min_support', 0.4)
        min_confidence = data.get('min_confidence', 0.4)
        
        # Run association rules analysis
        plot_base64, frequent_itemsets, association_rules, maximal_frequent_itemsets = run_association_rules(
            df, 
            min_support=min_support,
            min_confidence=min_confidence
        )
        
        return jsonify({
            "plot": plot_base64,
            "frequent_itemsets": frequent_itemsets,
            "association_rules": association_rules,
            "maximal_frequent_itemsets": maximal_frequent_itemsets
        })
    
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": "Unexpected error processing association rules"}), 500





#============================ Reduct ============================#
@app.route('/run-reduct', methods=['POST'])
def run_reduct_analysis():
    try:
        data = request.json
        
        if not data or 'filepath' not in data:
            return jsonify({"error": "Missing required filepath"}), 400
        
        df = pd.read_csv(data['filepath'])
        
        df.columns = [str(col).strip().replace(' ', '_').replace('-', '_').replace('\t', '_') for col in df.columns]
        
        decision_attr = data.get('decision_attr', None)
        
        if decision_attr and decision_attr not in df.columns:
            error_msg = f"Thuộc tính quyết định '{decision_attr}' không tồn tại trong dữ liệu"
            print(f"Lỗi: {error_msg}")
            return jsonify({"error": error_msg}), 400
            
        result = perform_rough_set_analysis(df, decision_attr)
        
        return jsonify(result)
    
    except ValueError as ve:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(ve)}), 400
    except KeyError as ke:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Thuộc tính không tồn tại: {str(ke)}"}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Lỗi không xác định: {str(e)}"}), 500
    



@app.route('/run-approximation', methods=['POST'])
def run_approximation_analysis():
    try:
        data = request.json
        
        if not data or 'filepath' not in data:
            return jsonify({"error": "Missing required filepath"}), 400
        
        if 'decision_attr' not in data or 'target_class' not in data or 'cond_attrs' not in data:
            return jsonify({"error": "Missing required parameters (decision_attr, target_class, cond_attrs)"}), 400
        
        df = pd.read_csv(data['filepath'])
        
        df.columns = [str(col).strip().replace(' ', '_').replace('-', '_').replace('\t', '_') for col in df.columns]
        
        from algorithms.reduct import calculate_approximations
        result = calculate_approximations(
            df, 
            decision_attr=data['decision_attr'], 
            target_class=data['target_class'],
            cond_attrs=data['cond_attrs']
        )
        
        return jsonify(result)
    
    except ValueError as ve:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(ve)}), 400
    except KeyError as ke:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Thuộc tính không tồn tại: {str(ke)}"}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Lỗi không xác định: {str(e)}"}), 500
    

@app.route('/run-dependency', methods=['POST'])
def run_dependency_analysis():
    try:
        data = request.json
        
        if not data or 'filepath' not in data:
            return jsonify({"error": "Missing required filepath"}), 400
        
        if 'decision_attr' not in data or 'cond_attrs' not in data:
            return jsonify({"error": "Missing required parameters (decision_attr, cond_attrs)"}), 400
        
        df = pd.read_csv(data['filepath'])
        
        df.columns = [str(col).strip().replace(' ', '_').replace('-', '_') for col in df.columns]
        
        from algorithms.reduct import calculate_dependency_result
        result = calculate_dependency_result(
            df, 
            decision_attr=data['decision_attr'],
            cond_attrs=data['cond_attrs']
        )
        
        return jsonify(result)
    
    except ValueError as ve:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(ve)}), 400
    except KeyError as ke:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Thuộc tính không tồn tại: {str(ke)}"}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Lỗi không xác định: {str(e)}"}), 500
    



#============================ Predict Naive Bayes ============================#
@app.route('/predict-naive-bayes', methods=['POST'])
def predict_naive_bayes_route():
    try:
        features = request.form.getlist('features[]')
        target = request.form.get('target')
        filepath = request.form.get('filepath')
        
        use_laplace = request.form.get('use_laplace', 'false').lower() == 'true'
        
        if not os.path.exists(filepath):
            return jsonify({"error": f"File không tồn tại: {filepath}"}), 404
        
        result = predict_naive_bayes(
            filepath, 
            features, 
            target, 
            use_laplace=use_laplace
        )
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    



#============================ Decision Tree ============================#
@app.route('/run-decision-tree', methods=['POST'])
def decision_tree_route():
    try:
        data = request.json
        
        if not data or 'filepath' not in data or 'features' not in data or 'target' not in data:
            return jsonify({"error": "Missing required parameters"}), 400
        
        if 'selected_data' in data and data['selected_data']:
            selected_data = data['selected_data']
        else:
            df = pd.read_csv(data['filepath'])
            selected_data = df.to_dict('records')
        
        criterion = data.get('criterion', 'entropy')
        
        results = run_decision_tree_analysis(
            selected_data, 
            data['features'], 
            data['target'],
            criterion
        )
        
        return jsonify(results)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    



#============================ K-Means ============================#
@app.route('/run-kmeans', methods=['POST'])
def kmeans_route():
    try:
        data = request.json
        
        if not data or 'filepath' not in data or 'n_clusters' not in data:
            return jsonify({"error": "Missing required parameters"}), 400
        
        results = run_kmeans_clustering(
            data['filepath'], 
            int(data['n_clusters'])
        )
        
        return jsonify(results)
    
    except Exception as e:
        import traceback
        traceback.print_exc()  # Print full traceback for debugging
        return jsonify({"error": str(e)}), 500
    



#============================ kohonen ============================#
@app.route('/run-kohonen', methods=['POST'])
def kohonen_route():
    try:
        # Nhận tham số từ frontend
        data = request.json
        
        # Kiểm tra dữ liệu đầu vào
        if not data or 'filepath' not in data:
            return jsonify({'error': 'Thiếu đường dẫn file dữ liệu'}), 400
        
        # Lấy các tham số tùy chọn
        epochs = data.get('epochs', 100)
        learning_rate = data.get('learning_rate', 0.1)
        num_neurons = data.get('num_neurons', 3)
        
        # Chạy thuật toán
        result = run_kohonen_clustering(
            data_path=data['filepath'],
            epochs=epochs,
            learning_rate=learning_rate,
            num_neurons=num_neurons
        )
        
        return jsonify(result)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    

if __name__ == '__main__':
    app.run(debug=True)