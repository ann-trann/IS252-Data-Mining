import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
import io
import base64

def plot_to_base64(plt):
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
    buffer.seek(0)
    plot_data = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    return plot_data

def create_feature_distribution_plot(df, target, selected_features=None):
    plt.figure(figsize=(16, 10))
    plt.suptitle(f'Feature Distribution by {target}', fontsize=16)
    features = list(selected_features.keys()) if selected_features else [col for col in df.columns if col != target.replace(' ', '_')]
    max_features = min(len(features), 4)
    features = features[:max_features]
    grid_size = 2 if max_features > 1 else 1
    
    for i, feature in enumerate(features, 1):
        plt.subplot(grid_size, grid_size, i)
        sns.countplot(data=df, x=feature, hue=target.replace(' ', '_'), palette='Set2')
        plt.title(f'{feature} Distribution')
        plt.xlabel(feature)
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        
        if i == 1:
            plt.legend(title=target, bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            plt.legend([], [], frameon=False)
    
    plt.tight_layout()
    return plot_to_base64(plt)


def predict_naive_bayes(filepath, features, target, use_laplace=False):
    df = pd.read_csv(filepath)
    target = target.replace('_', ' ')
    
    selected_features = {}
    for feature_str in features:
        feature, value = feature_str.split(':')
        selected_features[feature] = value
    X = df[[feature for feature in selected_features.keys()]]
    y = df[target.replace(' ', '_')]
    
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)
    
    encoders = {}
    X_encoded = []
    
    for feature in X.columns:
        le = LabelEncoder()
        encoded_feature = le.fit_transform(X[feature])
        encoders[feature] = le
        X_encoded.append(encoded_feature)
    
    X_encoded = np.array(X_encoded).T
    
    nb_model = MultinomialNB(alpha=1.0 if use_laplace else 0.0)
    nb_model.fit(X_encoded, y_encoded)
    
    prediction_input = []
    for feature in X.columns:
        encoded_value = encoders[feature].transform([selected_features[feature]])[0]
        prediction_input.append(encoded_value)

    prediction_input = np.array(prediction_input).reshape(1, -1)
    
    def format_calculation_steps(X_encoded, y_encoded, prediction_input, nb_model, le_target):
        steps = []
        
        class_counts = np.bincount(y_encoded)
        total_samples = len(y_encoded)
        prior_probs = class_counts / total_samples
        
        steps.append("Prior Probabilities:")
        for cls, prob in zip(le_target.classes_, prior_probs):
            steps.append(f"P({target} = {cls}) = {prob:.4f}")
            
        steps.append("\nLikelihood Calculation:")
        class_likelihoods = {cls_idx: [] for cls_idx, _ in enumerate(le_target.classes_)}
        
        for i, input_val in enumerate(prediction_input[0]):
            feature_name = X.columns[i]
            feature_val = selected_features[feature_name]
            
            for cls_idx, cls in enumerate(le_target.classes_):
                class_mask = y_encoded == cls_idx
                feature_mask = X_encoded[:, i] == input_val
                feature_class_count = np.sum(class_mask & feature_mask)
                total_class_count = np.sum(class_mask)
                
                if use_laplace:
                    unique_feature_vals = len(np.unique(X_encoded[:, i]))
                    likelihood = (feature_class_count + 1) / (total_class_count + unique_feature_vals)
                    steps.append(f"  P({feature_name} = {feature_val} | {target} = {cls}) = ({feature_class_count} + 1) / ({total_class_count} + {unique_feature_vals}) = {likelihood:.4f}")
                else:
                    likelihood = feature_class_count / total_class_count
                    steps.append(f"  P({feature_name} = {feature_val} | {target} = {cls}) = {feature_class_count} / {total_class_count} = {likelihood:.4f}")
                
                class_likelihoods[cls_idx].append(likelihood)
        steps.append("\nCalculating Product of Probabilities:")
        
        unnormalized_probs = {}
        
        for cls_idx, cls in enumerate(le_target.classes_):
            prior_prob = prior_probs[cls_idx]
            calculation = f"P({target} = {cls}) × " + " × ".join([f"P({X.columns[i]} = {selected_features[X.columns[i]]} | {target} = {cls})" 
                                                          for i in range(len(X.columns))])
            calculation += f" = {prior_prob:.4f}"
            
            for likelihood in class_likelihoods[cls_idx]:
                calculation += f" × {likelihood:.4f}"
            
            unnormalized_prob = prior_prob
            for likelihood in class_likelihoods[cls_idx]:
                unnormalized_prob *= likelihood
            
            calculation += f" = {unnormalized_prob:.6f}"
            steps.append(calculation)
            
            unnormalized_probs[cls] = unnormalized_prob
        steps.append("\nComparing Probabilities:")
        classes_list = list(unnormalized_probs.keys())
        values_list = list(unnormalized_probs.values())
        
        max_prob_idx = np.argmax(values_list)
        max_prob_class = classes_list[max_prob_idx]
        
        if len(classes_list) >= 2:
            comparison = f"P({target} = {classes_list[0]}) vs P({target} = {classes_list[1]}): {values_list[0]:.6f} vs {values_list[1]:.6f}"
            
            if values_list[0] > values_list[1]:
                comparison += f" → {classes_list[0]} có xác suất cao hơn"
            else:
                comparison += f" → {classes_list[1]} có xác suất cao hơn"
                
            steps.append(comparison)
        steps.append("\nFinal Prediction Probability:")
        max_prob_class = classes_list[np.argmax(values_list)]
        steps.append(f"Predicted {target}: {max_prob_class}")
        
        steps.append(f"Probability: {max(values_list):.6f}")
        
        return "\n".join(steps)

    class_likelihoods = {}
    for cls_idx, cls in enumerate(le_target.classes_):
        class_likelihoods[cls_idx] = []
        
        prior_prob = np.bincount(y_encoded)[cls_idx] / len(y_encoded)
        
        for i, input_val in enumerate(prediction_input[0]):
            class_mask = y_encoded == cls_idx
            feature_mask = X_encoded[:, i] == input_val
            feature_class_count = np.sum(class_mask & feature_mask)
            total_class_count = np.sum(class_mask)
            
            if use_laplace:
                unique_feature_vals = len(np.unique(X_encoded[:, i]))
                likelihood = (feature_class_count + 1) / (total_class_count + unique_feature_vals)
            else:
                likelihood = feature_class_count / total_class_count
            
            class_likelihoods[cls_idx].append(likelihood)
    
    unnormalized_probs = {}
    for cls_idx, cls in enumerate(le_target.classes_):
        prior_prob = np.bincount(y_encoded)[cls_idx] / len(y_encoded)
        unnormalized_prob = prior_prob
        for likelihood in class_likelihoods[cls_idx]:
            unnormalized_prob *= likelihood
        unnormalized_probs[cls] = unnormalized_prob
    
    classes_list = list(unnormalized_probs.keys())
    values_list = list(unnormalized_probs.values())
    max_prob_idx = np.argmax(values_list)
    manual_prediction = classes_list[max_prob_idx]
    
    total_unnormalized = sum(values_list)
    manual_probability = values_list[max_prob_idx] / total_unnormalized if total_unnormalized > 0 else 0
    
    plot_data = create_feature_distribution_plot(df, target, selected_features)
    calculation_text = format_calculation_steps(X_encoded, y_encoded, prediction_input, nb_model, le_target)
    
    return {
        "prediction": manual_prediction,
        "probability": float(manual_probability),
        "plot": plot_data,
        "calculation_steps": calculation_text
    }