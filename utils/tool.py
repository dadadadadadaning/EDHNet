import os
import random
import shutil

# 设置数据集文件夹路径
dataset_folder = '/home/zhangqing/RemoteDb/SSAD_Shadow_Annotation'

# 设置划分比例
train_val_ratio = 0.8
train_ratio = 0.9

# 获取所有图像和标签的文件名列表
image_folder = os.path.join(dataset_folder, 'NAIP_IRRG')
label_folder = os.path.join(dataset_folder, 'Shadow_Annotation')

image_files = os.listdir(image_folder)
label_files = os.listdir(label_folder)

# 确保图像和标签文件名对应
image_files.sort()
label_files.sort()

# 创建训练集、验证集和测试集的图像和标签文件夹
train_image_folder = '/home/zhangqing/RemoteDb/SSAD/train/img'
val_image_folder = '/home/zhangqing/RemoteDb/SSAD/val/img'
test_image_folder = '/home/zhangqing/RemoteDb/SSAD/test/img'

train_label_folder = '/home/zhangqing/RemoteDb/SSAD/train/label'
val_label_folder = '/home/zhangqing/RemoteDb/SSAD/val/label'
test_label_folder = '/home/zhangqing/RemoteDb/SSAD/test/label'

os.makedirs(train_image_folder, exist_ok=True)
os.makedirs(val_image_folder, exist_ok=True)
os.makedirs(test_image_folder, exist_ok=True)

os.makedirs(train_label_folder, exist_ok=True)
os.makedirs(val_label_folder, exist_ok=True)
os.makedirs(test_label_folder, exist_ok=True)

# 随机打乱数据集文件名
random.seed(42)  # 设置种子以保证可重复性
combined = list(zip(image_files, label_files))
random.shuffle(combined)
image_files[:], label_files[:] = zip(*combined)

# 计算划分的索引
total_samples = len(image_files)
train_val_split = int(total_samples * train_val_ratio)
train_split = int(train_val_split * train_ratio)

# 划分训练集、验证集和测试集
train_images = image_files[:train_split]
train_labels = label_files[:train_split]

val_images = image_files[train_split:train_val_split]
val_labels = label_files[train_split:train_val_split]

test_images = image_files[train_val_split:]
test_labels = label_files[train_val_split:]

# 将图像和标签复制到相应的文件夹中
def copy_files(src_folder, dst_folder, files):
    for file in files:
        src_path = os.path.join(src_folder, file)
        dst_path = os.path.join(dst_folder, file)
        shutil.copy(src_path, dst_path)

copy_files(image_folder, train_image_folder, train_images)
copy_files(label_folder, train_label_folder, train_labels)

copy_files(image_folder, val_image_folder, val_images)
copy_files(label_folder, val_label_folder, val_labels)

copy_files(image_folder, test_image_folder, test_images)
copy_files(label_folder, test_label_folder, test_labels)


