"""
构建 HeatWb 训练数据集
heatwb: 两条边界都是齐次条件时的基础温度场
输出: dataset_heatwb.npz
"""
import numpy as np
import glob
import re
import os

DATA_ROOT = './trainnoheat/heatwb'
OUTPUT_FILE = 'dataset_heatwb.npz'

COMBO_LIST = ['b1b1', 'b1b2', 'b1b3', 'b2b1', 'b2b2', 'b2b3', 'b3b1', 'b3b2', 'b3b3']


def parse_filename(filename):
    """解析文件名: 三种格式
    1. b1b1-0-0-10x10.npy (无c无h)
    2. b1b2-c10-10x10.npy (只有c)
    3. b3b3-c10-h10-10x10.npy (有c有h)
    """
    basename = os.path.basename(filename)

    # 格式3: b3b3-c10-h10-10x10.npy
    pattern = r'(\w+)-c(\d+)-h(\d+)-(\d+)x(\d+)\.npy'
    m = re.match(pattern, basename)
    if m:
        combo = m.group(1)
        c = int(m.group(2)) / 10.0  # 10 -> 1.0
        h = int(m.group(3))  # 10 -> 10
        w = int(m.group(4)) / 1000.0  # 10 -> 0.010
        h_rect = int(m.group(5)) / 1000.0
        return combo, h, c, w, h_rect

    # 格式2: b1b2-c10-10x10.npy
    pattern = r'(\w+)-c(\d+)-(\d+)x(\d+)\.npy'
    m = re.match(pattern, basename)
    if m:
        combo = m.group(1)
        c = int(m.group(2)) / 10.0
        h = 0
        w = int(m.group(3)) / 1000.0
        h_rect = int(m.group(4)) / 1000.0
        return combo, h, c, w, h_rect

    # 格式1: b1b1-0-0-10x10.npy (无c无h，默认c=1.0)
    pattern = r'(\w+)-0-0-(\d+)x(\d+)\.npy'
    m = re.match(pattern, basename)
    if m:
        combo = m.group(1)
        h = 0
        c = 1.0  # 默认导热系数 = 1.0
        w = int(m.group(2)) / 1000.0
        h_rect = int(m.group(3)) / 1000.0
        return combo, h, c, w, h_rect

    return None


def encode_boundary_onehot(type_str):
    """b1 -> [1,0,0], b2 -> [0,1,0], b3 -> [0,0,1]"""
    mapping = {'b1': [1, 0, 0], 'b2': [0, 1, 0], 'b3': [0, 0, 1]}
    return np.array(mapping[type_str], dtype=np.float32)


def build_dataset():
    all_X = []
    all_y = []
    all_combo = []
    all_b1_type = []
    all_b2_type = []
    all_c = []
    all_h = []
    all_W = []
    all_H = []
    all_filenames = []

    print('=' * 60)
    print('构建 HeatWb 数据集')
    print('=' * 60)

    for combo in COMBO_LIST:
        files = sorted(glob.glob(f'{DATA_ROOT}/{combo}/*.npy'))
        print(f'{combo}: {len(files)} 个文件')

        b1_type = combo[:2]  # 'b1', 'b2', 'b3'
        b2_type = combo[2:]  # 'b1', 'b2', 'b3'
        b1_oh = encode_boundary_onehot(b1_type)
        b2_oh = encode_boundary_onehot(b2_type)

        for f in files:
            parsed = parse_filename(f)
            if parsed is None:
                continue

            combo_name, h_val, c_val, w, h_rect = parsed

            # 输入特征: b1_type(3) + b2_type(3) + c + h + W + H
            X = np.concatenate([
                b1_oh,
                b2_oh,
                np.array([c_val], dtype=np.float32),
                np.array([h_val], dtype=np.float32),
                np.array([w], dtype=np.float32),
                np.array([h_rect], dtype=np.float32),
            ])

            # 输出: 温升场 (K)
            T = np.load(f).astype(np.float32)
            y = T - 293.15  # 转换为温升

            all_X.append(X)
            all_y.append(y)
            all_combo.append(combo_name)
            all_b1_type.append(b1_type)
            all_b2_type.append(b2_type)
            all_c.append(c_val)
            all_h.append(h_val)
            all_W.append(w)
            all_H.append(h_rect)
            all_filenames.append(f)

    all_X = np.stack(all_X, axis=0)
    all_y = np.stack(all_y, axis=0)
    all_combo = np.array(all_combo)
    all_b1_type = np.array(all_b1_type)
    all_b2_type = np.array(all_b2_type)
    all_c = np.array(all_c)
    all_h = np.array(all_h)
    all_W = np.array(all_W)
    all_H = np.array(all_H)
    all_filenames = np.array(all_filenames)

    print('\n' + '=' * 60)
    print(f'数据集统计:')
    print(f'  X shape: {all_X.shape}')
    print(f'  y shape: {all_y.shape}')
    print(f'  温升范围: [{all_y.min():.6f}, {all_y.max():.6f}] K')
    print(f'  温升均值: {all_y.mean():.6f} K')
    print(f'  温升标准差: {all_y.std():.6f} K')

    # 按 combo 分层划分训练/验证集
    train_idx_list = []
    val_idx_list = []
    indices = np.arange(len(all_X))

    for combo in COMBO_LIST:
        combo_mask = (all_combo == combo)
        combo_indices = indices[combo_mask]
        np.random.shuffle(combo_indices)
        split = int(0.9 * len(combo_indices))
        train_idx_list.append(combo_indices[:split])
        val_idx_list.append(combo_indices[split:])

    train_idx = np.concatenate(train_idx_list)
    val_idx = np.concatenate(val_idx_list)
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)

    print(f'\n训练集: {len(train_idx)} 样本')
    print(f'验证集: {len(val_idx)} 样本')

    # 训练集统计（用于归一化）
    print('\n输入特征统计（训练集）:')
    X_continuous = all_X[train_idx, 6:10]  # c, h, W, H
    for i, name in enumerate(['c', 'h', 'W', 'H']):
        print(f'  {name}: min={X_continuous[:, i].min():.4f}, max={X_continuous[:, i].max():.4f}')

    y_train = all_y[train_idx]
    print(f'\n输出温升统计（训练集）:')
    print(f'  均值: {y_train.mean():.6f} K')
    print(f'  标准差: {y_train.std():.6f} K')

    # 保存数据集
    np.savez_compressed(
        OUTPUT_FILE,
        X=all_X,
        y=all_y,
        train_idx=train_idx,
        val_idx=val_idx,
        combo=all_combo,
        b1_type=all_b1_type,
        b2_type=all_b2_type,
        c=all_c,
        h=all_h,
        W=all_W,
        H=all_H,
        filenames=all_filenames,
    )

    print(f'\n数据集已保存: {OUTPUT_FILE}')


if __name__ == '__main__':
    np.random.seed(42)
    build_dataset()
