import base64
import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

def plot_to_base64(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    plot_data = base64.b64encode(buffer.getvalue()).decode()
    plt.close(fig)
    return plot_data

class DecisionTree:
    def __init__(self):
        self.tree = None
        self.criterion = None
        self.rules = []
        self.max_depth = 0
    
    # Tính entropy của một mảng nhãn
    def entropy(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        entropy_value = -np.sum(probabilities * np.log2(probabilities))
        return entropy_value
    
    # Tính chỉ số gini của một mảng nhãn
    def gini(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        gini_value = 1 - np.sum(probabilities**2)
        return gini_value
    
    # Tính thông tin thu được (information gain) cho một thuộc tính
    def information_gain(self, X, y, feature):
        if self.criterion == 'entropy':
            parent_impurity = self.entropy(y)
        else:
            parent_impurity = self.gini(y)
        
        feature_values = np.unique(X[feature])
        weighted_child_impurity = 0
        
        for value in feature_values:
            child_indices = X[feature] == value
            child_y = y[child_indices]
            weight = len(child_y) / len(y)
            
            if self.criterion == 'entropy':
                if len(child_y) > 0:
                    child_impurity = self.entropy(child_y)
                else:
                    child_impurity = 0
            else:  # gini
                if len(child_y) > 0:
                    child_impurity = self.gini(child_y)
                else:
                    child_impurity = 0
                    
            weighted_child_impurity += weight * child_impurity
        
        information_gain = parent_impurity - weighted_child_impurity
        return information_gain

    # Tìm thuộc tính tốt nhất để chia dựa trên information gain
    def best_split(self, X, y, features):
        best_gain = -1
        best_feature = None
        
        for feature in features:
            gain = self.information_gain(X, y, feature)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature
        
        return best_feature, best_gain
    
    # Hàm đệ quy xây dựng cây quyết định
    def build_tree(self, X, y, features, depth=0):
        self.max_depth = max(self.max_depth, depth)
        
        if len(np.unique(y)) == 1:
            return {'class': y.iloc[0], 'samples': len(y), 'depth': depth}
        
        if len(features) == 0 or depth > 10:
            majority_class = y.value_counts().idxmax()
            return {'class': majority_class, 'samples': len(y), 'depth': depth}
        
        best_feature, best_gain = self.best_split(X, y, features)
        
        if best_gain <= 0:
            majority_class = y.value_counts().idxmax()
            return {'class': majority_class, 'samples': len(y), 'depth': depth}
        
        node = {
            'feature': best_feature,
            'gain': best_gain,
            'samples': len(y),
            'depth': depth,
            'values': {}
        }
        
        feature_values = np.unique(X[best_feature])
        for value in feature_values:
            indices = X[best_feature] == value
            if sum(indices) == 0:
                majority_class = y.value_counts().idxmax()
                node['values'][value] = {'class': majority_class, 'samples': 0, 'depth': depth+1}
            else:
                node['values'][value] = self.build_tree(
                    X[indices].reset_index(drop=True), 
                    y[indices].reset_index(drop=True), 
                    [f for f in features if f != best_feature],
                    depth + 1
                )
        
        return node
    
    # Xây dựng cây quyết định với tiêu chí cho trước
    def fit(self, X, y, criterion='entropy'):
        self.criterion = criterion
        self.rules = []
        self.max_depth = 0
        features = X.columns.tolist()
        self.tree = self.build_tree(X, y, features)
        target_name = y.name if hasattr(y, 'name') and y.name else "Class"
        self.extract_rules(self.tree, [], target_name)
        return self
    
    # Dự đoán nhãn cho một mẫu
    def predict_one(self, x, node=None):
        if node is None:
            node = self.tree
        
        if 'class' in node:
            return node['class']
        
        feature = node['feature']
        value = x[feature]
        
        if value not in node['values']:
            max_samples = -1
            most_common_value = None
            for val, subtree in node['values'].items():
                if subtree['samples'] > max_samples:
                    max_samples = subtree['samples']
                    most_common_value = val
            value = most_common_value
        
        return self.predict_one(x, node['values'][value])
    
    # Dự đoán nhãn cho nhiều mẫu
    def predict(self, X):
        return [self.predict_one(X.iloc[i]) for i in range(len(X))]
    
    # Trích xuất luật từ cây quyết định
    def extract_rules(self, node, conditions, target_name):
        if 'class' in node:
            rule = "IF " + " AND ".join(conditions) + f" THEN {target_name} = " + str(node['class'])
            if conditions:
                self.rules.append(rule)
            return
        feature = node['feature']
        for value, child_node in node['values'].items():
            new_conditions = conditions.copy()
            new_conditions.append(f"{feature} = {value}")
            self.extract_rules(child_node, new_conditions, feature)
    
    # Lấy danh sách các luật đã trích xuất từ cây quyết định
    def get_rules(self):
        return self.rules
    
    # Tính toán độ rộng cần thiết để hiển thị cây
    def calculate_tree_width(self, node):
        if 'class' in node:
            return 1
        
        width = 0
        for child_node in node['values'].values():
            width += self.calculate_tree_width(child_node)
        
        return max(1, width)
    
    # Tạo hình ảnh matplotlib để trực quan hóa cây quyết định
    def visualize_tree(self):
        tree_width = self.calculate_tree_width(self.tree)
        tree_height = self.max_depth + 1
        width_per_node = 3.0
        height_per_level = 3.0
        
        fig_width = max(12, tree_width * width_per_node)
        fig_height = max(10, tree_height * height_per_level)
        
        fig = Figure(figsize=(fig_width, fig_height), dpi=100)
        plt.rcParams.update({'font.size': 14})
        ax = fig.add_subplot(111)
        
        def plot_node(node, x, y, width, depth=0):
            if 'class' in node:
                ax.text(x, y, f"Class: {node['class']}\nSamples: {node['samples']}", 
                        bbox=dict(facecolor='lightgreen', edgecolor='green', boxstyle='round,pad=0.5'),
                        ha='center', va='center', fontsize=14)
                return 1 
            
            if self.criterion == 'entropy':
                metric_name = 'Gain'
            else:
                metric_name = 'Gini'
                
            ax.text(x, y, f"{node['feature']}\n{metric_name}: {node['gain']:.4f}\nSamples: {node['samples']}", 
                    bbox=dict(facecolor='lightblue', edgecolor='blue', boxstyle='round,pad=0.5'),
                    ha='center', va='center', fontsize=14)
            
            values = list(node['values'].keys())
            child_nodes = list(node['values'].values())
            
            child_widths = []
            for child_node in child_nodes:
                if 'class' in child_node:
                    child_widths.append(1)
                else:
                    child_width = 0
                    for grandchild in child_node['values'].values():
                        child_width += self.calculate_tree_width(grandchild)
                    child_widths.append(max(1, child_width))
            
            total_child_width = sum(child_widths)
            scaled_widths = [width * (w / total_child_width) for w in child_widths]
            
            child_positions = []
            current_pos = x - width/2
            for i, w in enumerate(scaled_widths):
                child_positions.append(current_pos + w/2)
                current_pos += w

            for i, (value, child_node) in enumerate(node['values'].items()):
                child_x = child_positions[i]
                child_y = y - 1
                
                ax.plot([x, child_x], [y-0.2, child_y+0.2], 'k-')
                ax.text((x + child_x)/2, (y + child_y)/2, str(value), 
                        bbox=dict(facecolor='white', edgecolor='white', alpha=0.9, boxstyle='round'),
                        ha='center', va='center', fontsize=13)

                plot_node(child_node, child_x, child_y, scaled_widths[i], depth+1)
            
            return width
        
        plot_node(self.tree, fig_width/2, tree_height - 0.5, fig_width-1)
        ax.axis('off')
        ax.set_xlim(0, fig_width)
        ax.set_ylim(0, tree_height)
        if self.criterion == 'entropy':
            fig.suptitle('Decision Tree using ID3 (Information Gain)', fontsize=18)
        else:
            fig.suptitle('Decision Tree using GINI Impurity', fontsize=18)
        
        fig.tight_layout()
        return fig

def run_decision_tree_analysis(data, features, target, criterion='entropy'):
    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
        all_columns = list(data[0].keys())
        df = pd.DataFrame(data, columns=all_columns)
    else:
        df = pd.DataFrame(data)
    
    X = df[features]
    y = df[target]
    
    dt_model = DecisionTree()
    dt_model.fit(X, y, criterion=criterion)
    
    predictions = dt_model.predict(X)
    correct_predictions = sum(predictions[i] == y.iloc[i] for i in range(len(y)))
    accuracy = correct_predictions / len(y)
    
    fig = dt_model.visualize_tree()
    decision_tree_plot = plot_to_base64(fig)
    
    rules = dt_model.get_rules()
    
    feature_counts = {feature: 0 for feature in features}
    def count_feature_usage(node):
        if 'feature' in node:
            feature_counts[node['feature']] += 1
            for child in node['values'].values():
                count_feature_usage(child)
    
    count_feature_usage(dt_model.tree)
    
    total_counts = sum(feature_counts.values())
    if total_counts > 0:
        feature_importance = {f: count/total_counts for f, count in feature_counts.items()}
    else:
        feature_importance = {f: 0 for f in features}
    
    fig, ax = plt.subplots(figsize=(10,6))
    indices = np.argsort([feature_importance[f] for f in features])[::-1]
    
    ax.set_title("Feature Importances", fontsize=18)
    ax.bar(range(len(features)), [feature_importance[features[i]] for i in indices])
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels([features[i] for i in indices], rotation=45, fontsize=14)
    ax.tick_params(axis='y', labelsize=14)
    plt.tight_layout()
    feature_importance_plot = plot_to_base64(fig)
    
    # Chuẩn bị kết quả trả về
    results = {
        "accuracy": float(accuracy),
        "feature_importance": feature_importance,
        "decision_tree_plot": decision_tree_plot,
        "feature_importance_plot": feature_importance_plot,
        "rules": rules,
        "classes": list(np.unique(y))
    }
    
    return results
