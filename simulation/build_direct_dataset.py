"""
E2-a: 构建 DirectNet 数据集 (纯数据驱动整场预测)

复用 dataset_heatwb.npz 的 combo/c/h/W/H 字段与 train/val 划分，
输出 y 换成 heat/ 完整温度场温升 (含热源+双边界active)。
输入扩展为 16 维全 one-hot 编码。

输入 (16):
  b1_type(3) + b2_type(3) + b1_state(2) + b2_state(2) + heat_flag(2) + c,h,W,H(4)
  DirectNet 数据全部为: 边界1/2均 active, 含热源 => b1_state=b2_state=[1,0], heat_flag=[1,0]

输出: dataset_direct.npz
"""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.abspath(__file__))
ONEHOT = {'b1': [1, 0, 0], 'b2': [0, 1, 0], 'b3': [0, 0, 1]}


def heatwb_to_heat_path(f):
    """heatwb 文件路径 -> 对应 heat 完整场路径"""
    f = str(f).replace('\\', '/').replace('./', '')
    heat_f = f.replace('/heatwb/', '/heat/')
    # b1b1: heatwb 命名 -0-0- ，heat 命名 -4-4-
    if '/b1b1/' in heat_f:
        heat_f = heat_f.replace('-0-0-', '-4-4-')
    return heat_f


def main():
    hw = np.load(os.path.join(ROOT, 'dataset_heatwb.npz'), allow_pickle=True)
    combo = hw['combo']
    c_arr, h_arr, W_arr, H_arr = hw['c'], hw['h'], hw['W'], hw['H']
    filenames = hw['filenames']
    train_idx_old = hw['train_idx'].astype(np.int64)
    val_idx_old = hw['val_idx'].astype(np.int64)

    n = len(filenames)
    X = np.zeros((n, 16), dtype=np.float32)
    y = np.zeros((n, 100, 100), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    print(f'构建 DirectNet 数据集, 共 {n} 个样本...')
    miss = 0
    for i in range(n):
        heat_path = heatwb_to_heat_path(filenames[i])
        if not os.path.exists(heat_path):
            miss += 1
            continue
        cb = str(combo[i])
        b1t, b2t = cb[0:2], cb[2:4]
        c, h, W, H = float(c_arr[i]), float(h_arr[i]), float(W_arr[i]), float(H_arr[i])
        # 16维: b1_type(3)+b2_type(3)+b1_state(2)+b2_state(2)+heat_flag(2)+c,h,W,H
        # DirectNet 全部 active + 含热源
        X[i] = np.array(
            ONEHOT[b1t] + ONEHOT[b2t] +
            [1, 0] +        # b1_state = active
            [1, 0] +        # b2_state = active
            [1, 0] +        # heat_flag = 有热源
            [c, h, W, H],
            dtype=np.float32,
        )
        T = np.load(heat_path).astype(np.float32)
        y[i] = T - 293.15
        valid[i] = True

    print(f'有效样本: {valid.sum()}, 缺失: {miss}')

    # 仅保留有效样本，并重映射 train/val 划分
    valid_idx = np.where(valid)[0]
    old_to_new = {old: new for new, old in enumerate(valid_idx)}
    X = X[valid_idx]
    y = y[valid_idx]
    combo_v = combo[valid_idx]

    train_idx = np.array([old_to_new[i] for i in train_idx_old if i in old_to_new], dtype=np.int64)
    val_idx = np.array([old_to_new[i] for i in val_idx_old if i in old_to_new], dtype=np.int64)

    print(f'X shape: {X.shape}, y shape: {y.shape}')
    print(f'温升范围: [{y.min():.4f}, {y.max():.4f}] K')
    print(f'Train: {len(train_idx)}, Val: {len(val_idx)}')
    print(f'输入示例 X[0]: {X[0]}')

    np.savez_compressed(
        os.path.join(ROOT, 'dataset_direct.npz'),
        X=X, y=y, train_idx=train_idx, val_idx=val_idx, combo=combo_v,
    )
    print('已保存 dataset_direct.npz')


if __name__ == '__main__':
    main()
