import os
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def count_labels_in_file(file_path):
    label_counts = defaultdict(int)
    data = pd.read_csv(file_path, delim_whitespace=True, header=None)
    labels = data.iloc[:, -1]
    
    for label in labels:
        label_counts[label] += 1
    
    return label_counts

def count_labels_in_folder(folder_path, max_workers=4):
    label_counts = defaultdict(int)
    txt_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.txt')]
    
    # 使用ThreadPoolExecutor进行多线程处理
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {executor.submit(count_labels_in_file, file_path): file_path for file_path in txt_files}
        
        for future in tqdm(as_completed(future_to_file), total=len(txt_files), desc=f'Processing {os.path.basename(folder_path)}'):
            file_label_counts = future.result()
            for label, count in file_label_counts.items():
                label_counts[label] += count
    
    return label_counts

# 定义Train和Test文件夹路径
train_folder = 'Train'
test_folder = 'Test'

# 统计Train和Test文件夹中的标签数量
train_label_counts = count_labels_in_folder(train_folder)
test_label_counts = count_labels_in_folder(test_folder)

# 获取所有出现过的标签并排序
all_labels = sorted(set(train_label_counts.keys()).union(set(test_label_counts.keys())))

# 输出结果并保存到txt文件
output_file = 'label_counts.txt'
with open(output_file, 'w') as f:
    header = f"{'标签':<10}{'Train样本数':<15}{'Test样本数':<15}{'Train/Test比值':<20}\n"
    f.write(header)
    for label in all_labels:
        train_count = train_label_counts.get(label, 0)
        test_count = test_label_counts.get(label, 0)
        ratio = train_count / test_count if test_count != 0 else 'NaN'  # 处理Test标签数为0的情况
        line = f"{label:<10}{train_count:<15}{test_count:<15}{ratio:<20}\n"
        f.write(line)

print(f"结果已保存到 {output_file}")

