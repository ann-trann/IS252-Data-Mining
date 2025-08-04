import pandas as pd
import itertools

def read_csv(file_path):
    """Đọc dữ liệu từ tệp CSV."""
    return pd.read_csv(file_path)

# ----------------------------------------
# 1. Xấp xỉ dưới, trên, độ chính xác
# ----------------------------------------
def approx_and_accuracy(df, target_class=None, cond_attrs=None, decision_attr=None):
    """Tính xấp xỉ dưới, trên và độ chính xác."""
    if target_class is None:
        decision_attr = df.columns[-1]
        target_class = df[decision_attr].unique()[0]
    
    if decision_attr is None:
        decision_attr = df.columns[-1]
        
    if cond_attrs is None:
        cond_attrs = list(df.columns[1:-1])
    
    X = set(df[df[decision_attr] == target_class]["ID"])
    grouped = df.groupby(cond_attrs)
    equiv_classes = [set(group["ID"]) for _, group in grouped]
    
    lower = set()
    upper = set()
    for block in equiv_classes:
        if block.issubset(X):
            lower |= block
        if block & X:
            upper |= block
            
    alpha = round(len(lower) / len(upper), 2) if upper else 0.0
    return lower, upper, alpha

# ----------------------------------------
# 2. Ma trận phân biệt
# ----------------------------------------
def build_discernibility_matrix(df, attributes=None, decision_attr=None):
    """Tạo ma trận phân biệt."""
    if attributes is None:
        attributes = list(df.columns[1:-1])
        
    if decision_attr is None:
        decision_attr = df.columns[-1]
        
    n = len(df)
    matrix = []
    for i in range(n):
        for j in range(i + 1, n):
            if df.loc[i, decision_attr] != df.loc[j, decision_attr]:
                diff_attrs = frozenset(attr for attr in attributes if df.loc[i, attr] != df.loc[j, attr])
                if diff_attrs:
                    matrix.append(diff_attrs)
    return matrix

# ----------------------------------------
# 3. Tìm tất cả reducts tối thiểu
# ----------------------------------------
def find_all_reducts(matrix, attributes):
    all_reducts = []
    for r in range(1, len(attributes) + 1):
        for combo in itertools.combinations(attributes, r):
            combo_set = set(combo)
            if all(any(attr in combo_set for attr in clause) for clause in matrix):
                if not any(set(r_).issubset(combo_set) for r_ in all_reducts):
                    all_reducts.append(combo)
    return all_reducts

# ----------------------------------------
# 4. Sinh các luật quyết định 100%
# ----------------------------------------
def generate_perfect_rules(df, reduct_attrs, decision_attr=None):
    if decision_attr is None:
        decision_attr = df.columns[-1]
    
    try:
        rules = []
        reduct_attrs_list = list(reduct_attrs) if isinstance(reduct_attrs, (list, tuple)) else [reduct_attrs]
        
        missing_attrs = [attr for attr in reduct_attrs_list if attr not in df.columns]
        if missing_attrs:
            raise ValueError(f"Các thuộc tính sau không tồn tại trong dữ liệu: {missing_attrs}")
        
        grouped = df.groupby(reduct_attrs_list)
        
        for values, group in grouped:
            if not isinstance(values, tuple):
                values = (values,)
            
            decisions = group[decision_attr].unique()
            if len(decisions) == 1:
                condition_dict = {}
                for i, attr in enumerate(reduct_attrs_list):
                    if i < len(values):
                        condition_dict[attr] = values[i]
                
                rule = {
                    "IF": condition_dict,
                    "THEN": decisions[0],
                    "objects": list(group["ID"])
                }
                rules.append(rule)
        
        return rules
    except Exception as e:
        print(f"Lỗi trong generate_perfect_rules: {str(e)}")
        print(f"reduct_attrs: {reduct_attrs}, type: {type(reduct_attrs)}")
        if isinstance(reduct_attrs, (list, tuple)):
            print(f"Danh sách thuộc tính: {', '.join(reduct_attrs)}")
        raise

# ----------------------------------------
# 5. Phụ thuộc thuộc tính γ(C, D)
# ----------------------------------------
def dependency(df, cond_attrs, decision_attr=None):
    if decision_attr is None:
        decision_attr = df.columns[-1]
        
    U = set(df["ID"])
    decision_partitions = df.groupby(decision_attr)
    decision_classes = [set(group["ID"]) for _, group in decision_partitions]
    cond_partitions = df.groupby(cond_attrs)
    cond_classes = [set(group["ID"]) for _, group in cond_partitions]

    lower_total = 0
    for decision_class in decision_classes:
        lower_approx = set()
        for block in cond_classes:
            if block.issubset(decision_class):
                lower_approx |= block
        lower_total += len(lower_approx)

    gamma = round(lower_total / len(U), 3)
    return gamma


# Tìm các lớp tương đương dựa trên tập thuộc tính
def get_equivalence_classes(df, attributes):
    groups = {}
    for idx, row in df.iterrows():
        try:
            if all(attr in df.columns for attr in attributes):
                key = ';'.join(str(row[attr]) for attr in attributes)
                if key not in groups:
                    groups[key] = []
                groups[key].append(row['ID'])
        except Exception:
            continue
    return groups

# Tính xấp xỉ dưới của X qua tập thuộc tính B
def lower_approximation(equivalence_classes, X):
    lower_approx = set()
    for key, indices in equivalence_classes.items():
        if set(indices).issubset(X):
            lower_approx.update(indices)
    return lower_approx

# Tính xấp xỉ trên của X qua tập thuộc tính B
def upper_approximation(equivalence_classes, X):
    upper_approx = set()
    for key, indices in equivalence_classes.items():
        if set(indices) & X:
            upper_approx.update(indices)
    return upper_approx

# Tính độ chính xác của tập thô
def accuracy_of_rough_set(lower_approx, upper_approx):
    if not upper_approx:
        return 0
    return len(lower_approx) / len(upper_approx)

# Tính phụ thuộc thuộc tính
def calculate_dependency(data, condition_attributes, decision_attribute=None):
    return dependency(data, condition_attributes, decision_attribute)

# Format kết quả lớp tương đương theo một thuộc tính
def format_equivalence_by_attribute(equivalence_classes, attribute):
    result = f"Lớp tương đương theo thuộc tính '{attribute}':\n"
    for key, ids in equivalence_classes.items():
        result += f"- Nhóm {key}: {sorted(ids)}\n"
    return result

# Format kết quả lớp tương đương theo tất cả thuộc tính
def format_all_equivalence_classes(equivalence_classes):
    result = "Lớp tương đương theo tất cả các thuộc tính:\n"
    for key, ids in equivalence_classes.items():
        result += f"- Nhóm {key}: {sorted(ids)}\n"
    return result

# Format kết quả xấp xỉ trên và dưới
def format_approximations(lower_approx, upper_approx):
    result = "Xấp xỉ dưới của X qua tập thuộc tính B:\n"
    result += f"- {sorted(lower_approx)}\n\n"
    result += "Xấp xỉ trên của X qua tập thuộc tính B:\n"
    result += f"- {sorted(upper_approx)}"
    return result

# Format kết quả độ chính xác của tập thô
def format_accuracy(lower_approx, upper_approx):
    if not upper_approx:
        return "Độ chính xác của tập thô: 0.00"
    accuracy = round(len(lower_approx) / len(upper_approx), 2)
    return f"Độ chính xác của tập thô: {accuracy:.2f}"

# Format kết quả phụ thuộc thuộc tính
def format_dependency(dependency, condition_attrs, decision_attr):
    return f"Phụ thuộc thuộc tính của {decision_attr} vào {condition_attrs}: {dependency:.3f}"

# Format kết quả các luật quyết định
def format_rules(rules, reduct_idx):
    if not rules:
        return f"Luật từ reduct {reduct_idx}: Không có luật 100% cho reduct này."
    
    result = f"Luật từ reduct {reduct_idx}: {set(next(iter(rules))['IF'].keys()) if rules else set()}\n"
    for rule in rules:
        cond_str = " và ".join([f"{k} = {v}" for k, v in rule["IF"].items()])
        result += f"  Nếu {cond_str} ⇒ {rule['THEN']} (áp dụng cho: {rule['objects']})\n"
    return result

# Format kết quả các rút gọn
def format_reducts(reducts):
    result = f"===== Tìm thấy {len(reducts)} reduct(s) =====\n"
    for i, reduct in enumerate(reducts, 1):
        result += f"  {i}. {set(reduct)}\n"
    return result

# Tính các xấp xỉ cho một lớp mục tiêu cụ thể
def calculate_approximations(df, decision_attr, target_class, cond_attrs):
    if 'ID' not in df.columns:
        df['ID'] = [f"X{i+1}" for i in range(len(df))]
        cols = df.columns.tolist()
        cols.remove('ID')
        cols = ['ID'] + cols
        df = df[cols]
    
    if decision_attr not in df.columns:
        raise ValueError(f"Thuộc tính quyết định '{decision_attr}' không tồn tại trong dữ liệu")
    
    unique_values = df[decision_attr].unique()
    if target_class not in unique_values:
        raise ValueError(f"Giá trị '{target_class}' không tồn tại trong thuộc tính '{decision_attr}'")
    
    missing_attrs = [attr for attr in cond_attrs if attr not in df.columns]
    if missing_attrs:
        raise ValueError(f"Các thuộc tính điều kiện sau không tồn tại trong dữ liệu: {missing_attrs}")
    
    # Calculate approximations
    X = set(df[df[decision_attr] == target_class]["ID"])
    
    # Get equivalence classes based on condition attributes
    equivalence_classes = get_equivalence_classes(df, cond_attrs)
    
    # Calculate lower and upper approximations
    lower_approx = lower_approximation(equivalence_classes, X)
    upper_approx = upper_approximation(equivalence_classes, X)
    
    # Calculate accuracy
    accuracy = accuracy_of_rough_set(lower_approx, upper_approx)
    
    # Format results
    formatted_approximations = format_approximations(lower_approx, upper_approx)
    formatted_accuracy = format_accuracy(lower_approx, upper_approx)
    
    return {
        "approximations": {
            "raw": {
                "lower": list(lower_approx),
                "upper": list(upper_approx),
                "accuracy": float(accuracy)
            },
            "formatted": formatted_approximations,
            "formatted_accuracy": formatted_accuracy
        }
    }

# Tính phụ thuộc thuộc tính
def calculate_dependency_result(df, decision_attr, cond_attrs):
    if 'ID' not in df.columns:
        df['ID'] = [f"X{i+1}" for i in range(len(df))]
        cols = df.columns.tolist()
        cols.remove('ID')
        cols = ['ID'] + cols
        df = df[cols]
    
    if decision_attr not in df.columns:
        raise ValueError(f"Thuộc tính quyết định '{decision_attr}' không tồn tại trong dữ liệu")
    
    missing_attrs = [attr for attr in cond_attrs if attr not in df.columns]
    if missing_attrs:
        raise ValueError(f"Các thuộc tính điều kiện sau không tồn tại trong dữ liệu: {missing_attrs}")
    
    U = set(df["ID"])
    
    cond_partitions = df.groupby(cond_attrs)
    cond_classes = {';'.join([str(val) for val in key]) if isinstance(key, tuple) else str(key): 
                    set(group["ID"]) for key, group in cond_partitions}
    
    decision_partitions = df.groupby(decision_attr)
    decision_classes = {str(key): set(group["ID"]) for key, group in decision_partitions}
    
    lower_approx_by_class = {}
    for dec_class_name, dec_class_set in decision_classes.items():
        lower_approx = set()
        for cond_class_set in cond_classes.values():
            if cond_class_set.issubset(dec_class_set):
                lower_approx |= cond_class_set
        lower_approx_by_class[dec_class_name] = lower_approx
    
    pos_region = set()
    for lower_set in lower_approx_by_class.values():
        pos_region |= lower_set
    
    dep_value = round(len(pos_region) / len(U), 3) if len(U) > 0 else 0.0
    
    step_details = []
    
    # Step 1: Universe set
    step_details.append(f"Bước 1: Xác định tập vũ trụ U = {{{', '.join(sorted(str(x) for x in U))}}}, |U| = {len(U)}")
    
    # Step 2: Equivalence classes by condition attributes
    step_details.append(f"Bước 2: Xác định các lớp tương đương U/{', '.join(cond_attrs)}:")
    for key, val_set in cond_classes.items():
        step_details.append(f"   - Lớp [{key}] = {{{', '.join(sorted(str(x) for x in val_set))}}}")
    
    # Step 3: Equivalence classes by decision attribute
    step_details.append(f"Bước 3: Xác định các lớp tương đương U/{decision_attr}:")
    for dec_val, dec_set in decision_classes.items():
        step_details.append(f"   - Lớp {decision_attr}={dec_val}: X_{dec_val} = {{{', '.join(sorted(str(x) for x in dec_set))}}}")
    
    # Step 4: Calculate lower approximations for each decision class
    step_details.append(f"Bước 4: Tính xấp xỉ dưới cho mỗi lớp quyết định:")
    for dec_val, lower_set in lower_approx_by_class.items():
        step_details.append(f"   - POS_{', '.join(cond_attrs)}(X_{dec_val}) = {{{', '.join(sorted(str(x) for x in lower_set))}}}")
    
    # Step 5: Calculate total positive region
    step_details.append(f"Bước 5: Tính vùng dương POS_{', '.join(cond_attrs)}({decision_attr}) = {{{', '.join(sorted(str(x) for x in pos_region))}}}")
    
    # Step 6: Calculate dependency value
    step_details.append(f"Bước 6: Tính phụ thuộc thuộc tính γ({', '.join(cond_attrs)}, {decision_attr}) = |POS_{', '.join(cond_attrs)}({decision_attr})| / |U| = {len(pos_region)}/{len(U)} = {dep_value:.3f}")
    
    # Format result
    result = "Phụ thuộc toàn phần" if dep_value == 1.0 else "Phụ thuộc riêng phần"
    formatted_dependency = f"Phụ thuộc thuộc tính của {decision_attr} vào {cond_attrs}:\nγ = {dep_value:.3f} => {result}"
    
    details = "\n".join(step_details)
    
    return {
        "dependency": {
            "raw": float(dep_value),
            "formatted": formatted_dependency,
            "details": details
        }
    }

# Thực hiện phân tích tập thô
def perform_rough_set_analysis(df, decision_attr=None):
    if 'ID' not in df.columns:
        df['ID'] = [f"X{i+1}" for i in range(len(df))]
        cols = df.columns.tolist()
        cols.remove('ID')
        cols = ['ID'] + cols
        df = df[cols]
    
    attributes = list(df.columns[1:-1])
    
    if decision_attr is None:
        decision_attr = df.columns[-1]
    
    # 1. Lớp tương đương theo từng thuộc tính
    equivalence_by_attr = {}
    formatted_eq_by_attr = {}
    for attribute in attributes:
        if attribute in df.columns:
            eq_classes = get_equivalence_classes(df, [attribute])
            equivalence_by_attr[attribute] = eq_classes
            formatted_eq_by_attr[attribute] = format_equivalence_by_attribute(eq_classes, attribute)
    
    # 2. Lớp tương đương theo tất cả các thuộc tính
    eq_classes_all = get_equivalence_classes(df, attributes)
    formatted_eq_all = format_all_equivalence_classes(eq_classes_all)
    
    # 3. Tính xấp xỉ dưới, trên và độ chính xác
    target_class = df[decision_attr].unique()[0]
    lower_approx, upper_approx, accuracy = approx_and_accuracy(df, target_class, attributes, decision_attr)
    formatted_approximations = format_approximations(lower_approx, upper_approx)
    formatted_accuracy = format_accuracy(lower_approx, upper_approx)
    
    # 4. Tính phụ thuộc thuộc tính cho các tập con thuộc tính
    dependency_values = {}
    formatted_dependencies = []
    
    cond_sets = []
    
    for attribute in attributes:
        if attribute in df.columns:
            cond_sets.append([attribute])
    
    if len(attributes) >= 2:
        for i in range(len(attributes)):
            for j in range(i + 1, len(attributes)):
                if attributes[i] in df.columns and attributes[j] in df.columns:
                    cond_sets.append([attributes[i], attributes[j]])
    
    all_exist = all(attr in df.columns for attr in attributes)
    if all_exist:
        cond_sets.append(attributes)
    
    for cond in cond_sets:
        try:
            dep_value = dependency(df, cond, decision_attr)
            dependency_values[str(cond)] = dep_value
            result = "Phụ thuộc toàn phần" if dep_value == 1.0 else "Phụ thuộc riêng phần"
            formatted_dependencies.append(f"- {cond}: γ = {dep_value:.3f} => {result}")
        except Exception as e:
            pass
    
    formatted_dependency = "\n".join(formatted_dependencies)
    
    # 5. Tìm các rút gọn
    matrix = build_discernibility_matrix(df, attributes, decision_attr)
    reducts = find_all_reducts(matrix, attributes)
    formatted_reducts = format_reducts(reducts)
    
    # 6. Tạo các luật quyết định 100%
    rules_by_reduct = {}
    formatted_rules = []
    
    for i, reduct in enumerate(reducts, 1):
        if all(attr in df.columns for attr in reduct):
            try:
                rules = generate_perfect_rules(df, reduct, decision_attr)
                rules_by_reduct[f"reduct_{i}"] = rules
                formatted_rules.append(format_rules(rules, i))
            except Exception as e:
                error_msg = f"Luật từ reduct {i}: Lỗi khi tạo luật - {str(e)}"
                formatted_rules.append(error_msg)
        else:
            error_msg = f"Luật từ reduct {i}: Bỏ qua do một số thuộc tính không tồn tại trong dữ liệu"
            formatted_rules.append(error_msg)
    
    return {
        "equivalence_by_attribute": {
            "raw": equivalence_by_attr,
            "formatted": formatted_eq_by_attr
        },
        "equivalence_all_attributes": {
            "raw": eq_classes_all,
            "formatted": formatted_eq_all
        },
        "approximations": {
            "raw": {
                "lower": list(lower_approx),
                "upper": list(upper_approx),
                "accuracy": float(accuracy)
            },
            "formatted": formatted_approximations,
            "formatted_accuracy": formatted_accuracy
        },
        "dependency": {
            "raw": dependency_values,
            "formatted": formatted_dependency
        },
        "reducts": {
            "raw": [list(reduct) for reduct in reducts],
            "formatted": formatted_reducts
        },
        "rules": {
            "raw": rules_by_reduct,
            "formatted": "\n".join(formatted_rules)
        }
    }