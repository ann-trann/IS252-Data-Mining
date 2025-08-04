import matplotlib.pyplot as plt
import base64
import io
import pandas as pd
from itertools import combinations

def preprocess_transactions(df):
    transactions = {}
    
    if df.empty:
        raise ValueError("Không tìm thấy giao dịch")
    
    if df.shape[1] < 2:
        raise ValueError("DataFrame cần ít nhất 2 cột: Transaction ID và Item")
    
    for index, row in df.iterrows():
        trans_id = row[0]
        item = row[1]
        if pd.isna(trans_id) or pd.isna(item):
            continue 
        if trans_id not in transactions:
            transactions[trans_id] = set()
        transactions[trans_id].add(str(item).strip())
    
    if not transactions:
        raise ValueError("Không có giao dịch hợp lệ sau khi tiền xử lý")
    
    return transactions


# Tính support cho một tập mặt hàng
def calculate_support(itemset, transactions):
    count = sum(1 for items in transactions.values() if itemset.issubset(items))
    return count / len(transactions)


# Thuật toán Apriori tìm tập phổ biến.
def apriori(transactions, min_support):
    if not 0 <= min_support <= 1:
        raise ValueError("min_support phải nằm trong khoảng [0, 1]")
    
    items = set(item for sublist in transactions.values() for item in sublist)
    
    current_itemsets = [{item} for item in items]
    frequent_itemsets = {}
    
    k = 1
    while current_itemsets:
        candidates = {}
        for itemset in current_itemsets:
            support = calculate_support(itemset, transactions)
            if support >= min_support:
                candidates[frozenset(itemset)] = support
        
        frequent_itemsets.update(candidates)
        
        current_itemsets = []
        candidate_keys = list(candidates.keys())
        for i, j in combinations(range(len(candidate_keys)), 2):
            union_set = set(candidate_keys[i]).union(candidate_keys[j])
            if len(union_set) == k + 1 and union_set not in current_itemsets:
                current_itemsets.append(union_set)
        
        k += 1
    
    return sorted(frequent_itemsets.items(), key=lambda x: len(x[0]))

# Tìm tập phổ biến tối đa từ tập phổ biến
def find_maximal_frequent_itemsets(frequent_itemsets):
    if not frequent_itemsets:
        return []
    
    sorted_items = sorted(frequent_itemsets, key=lambda x: len(x[0]), reverse=True)
    maximal_itemsets = []
    seen = set()
    
    for itemset, _ in sorted_items:
        itemset = frozenset(itemset)
        if not any(itemset.issubset(maximal) for maximal in maximal_itemsets):
            maximal_itemsets.append(itemset)
            seen.add(itemset)
    
    return maximal_itemsets


# Tính độ tin cậy của luật kết hợp
def calculate_confidence(A, B, transactions):
    union_set = A.union(B)
    
    support_union = calculate_support(union_set, transactions)
    support_A = calculate_support(A, transactions)
    
    if support_A == 0:
        raise ValueError(f"Support của {A} bằng 0, không thể tính confidence")
    return support_union / support_A


# Tạo luật kết hợp từ tập phổ biến
def generate_association_rules(frequent_itemsets, transactions, min_confidence):
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence phải nằm trong khoảng [0, 1]")
    
    rules = []
    for itemset, _ in frequent_itemsets:
        itemset = set(itemset)
        for r in range(1, len(itemset)):
            for A in combinations(itemset, r):
                A = set(A)
                B = itemset - A
                if B:
                    try:
                        confidence = calculate_confidence(A, B, transactions)
                        if confidence >= min_confidence:
                            rules.append((A, B, confidence))
                    except ValueError:
                        continue
    
    return rules


# Vẽ biểu đồ cột của support
def plot_association_rules(frequent_itemsets):
    if not frequent_itemsets:
        return None
    
    with io.BytesIO() as buffer:
        plt.figure(figsize=(10, 6))
        itemsets = [', '.join(map(str, itemset)) for itemset, _ in frequent_itemsets]
        supports = [support for _, support in frequent_itemsets]
        
        plt.bar(itemsets, supports)
        plt.title('Frequent Itemsets Support')
        plt.xlabel('Itemsets')
        plt.ylabel('Support')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        plot_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()
    
    return plot_base64


# Chạy phân tích luật kết hợp hoàn chỉnh
def run_association_rules(df, min_support=0.4, min_confidence=0.4):
    try:
        transactions = preprocess_transactions(df)
        frequent_itemsets = apriori(transactions, min_support)
        plot_base64 = plot_association_rules(frequent_itemsets)
        maximal_frequent_itemsets = find_maximal_frequent_itemsets(frequent_itemsets)
        association_rules = generate_association_rules(
            frequent_itemsets, transactions, min_confidence
        )
        
        def format_itemsets(itemsets):
            return '\n'.join([
                f"{set(itemset)}: {support:.2f}" 
                for itemset, support in itemsets
            ])
        
        def format_rules(rules):
            return '\n'.join([
                f"{set(A)} => {set(B)}, confidence: {confidence:.2f}"
                for A, B, confidence in rules
            ])
        
        frequent_itemsets_str = format_itemsets(frequent_itemsets)
        maximal_frequent_itemsets_str = '\n'.join([str(set(itemset)) for itemset in maximal_frequent_itemsets])
        association_rules_str = format_rules(association_rules)
        
        return (
            plot_base64, 
            frequent_itemsets_str, 
            association_rules_str, 
            maximal_frequent_itemsets_str
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"Lỗi: {str(e)}", "", ""