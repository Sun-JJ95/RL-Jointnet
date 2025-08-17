import os
import numpy as np

# 获取当前工作目录
current_directory = os.getcwd()

# 读取 'Processed_Data_dense' 文件夹中的所有 .txt 文件
data_folder = os.path.join(current_directory, 'Processed_Data_dense')
txt_files = [f for f in os.listdir(data_folder) if f.endswith('.txt')]

# 创建 'Train' 和 'Test' 目录，如果它们不存在
train_folder = os.path.join(current_directory, 'Train')
test_folder = os.path.join(current_directory, 'Test')

os.makedirs(train_folder, exist_ok=True)
os.makedirs(test_folder, exist_ok=True)

# 计算8:2划分的索引
split_index = int(len(txt_files) * 0.8)

# 分割文件列表
train_files = txt_files[:split_index]
test_files = txt_files[split_index:]

# 处理训练集文件
for txt_file in train_files:
    # 读取文件路径
    file_path = os.path.join(data_folder, txt_file)
    
    # 加载数据
    data = np.loadtxt(file_path)
    
    # 处理前三列
    xyz = data[:, :3]
    
    # 减去最小值
    min_val = np.min(xyz, axis=0)
    xyz -= min_val
    
    # 同时除以xyz中最大的最大值
    max_val = np.max(xyz)
    xyz /= max_val
    
    # 保存处理后的数据到 'Train' 目录
    data[:, :3] = xyz
    np.savetxt(os.path.join(train_folder, txt_file), data, fmt='%f')

# 处理测试集文件
for txt_file in test_files:
    # 读取文件路径
    file_path = os.path.join(data_folder, txt_file)
    
    # 加载数据
    data = np.loadtxt(file_path)
    
    # 处理前三列
    xyz = data[:, :3]
    
    # 减去最小值
    min_val = np.min(xyz, axis=0)
    xyz -= min_val
    
    # 同时除以xyz中最大的最大值
    max_val = np.max(xyz)
    xyz /= max_val
    
    # 保存处理后的数据到 'Test' 目录
    data[:, :3] = xyz
    np.savetxt(os.path.join(test_folder, txt_file), data, fmt='%f')

print("Processing complete. Files saved to 'Train' and 'Test' directories with an 8:2 file split.")

