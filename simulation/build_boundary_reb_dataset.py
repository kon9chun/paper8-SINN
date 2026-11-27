"""
构建 BoundaryNet 训练/验证数据集

来源:
  trainnoheat/reb1/{combo}/*.npy  边界1 active, 边界2 homogeneous
  trainnoheat/reb2/{combo}/*.npy  边界2 active, 边界1 homogeneous

输出:
  dataset_boundary_reb.npz

X 特征维度 12:
  direction(2) + active_type(3) + ref_type(3) + c + h + W + H

y:
  温升场 theta = T - 293.15, shape=(100,100)

划分:
  StratifiedShuffleSplit, train=90%, val=10%, strata=direction/combo
"""
import glob
import os
import re
import sys
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

sys.stdout.reconfigure(encoding='utf-8')

T0 = 293.15
OUT_FILE = 'dataset_boundary_reb.npz'
EXPECTED_SHAPE = (100, 100)
EXPECTED_TOTAL = 60736

COMBOS = ['b1b1', 'b1b2', 'b1b3', 'b2b1', 'b2b2', 'b2b3', 'b3b1', 'b3b2', 'b3b3']
BC_MAP = {
    'b1': np.array([1, 0, 0], dtype=np.float32),  # Dirichlet
    'b2': np.array([0, 1, 0], dtype=np.float32),  # Neumann
    'b3': np.array([0, 0, 1], dtype=np.float32),  # Robin
}

WH_PAT = re.compile(r'(\d+)x(\d+)\.npy$')
C_PAT = re.compile(r'c(\d+)')
H_PAT = re.compile(r'h(\d+)')


def parse_file(fpath):
    rel_path = os.path.relpath(fpath, '.').replace(os.sep, '/')
    parts = rel_path.split('/')
    fname = parts[-1]

    if len(parts) < 4:
        return None

    direction = parts[-3]  # reb1 or reb2
    combo = parts[-2]
    if direction not in ('reb1', 'reb2') or combo not in COMBOS:
        return None

    wh = WH_PAT.search(fname)
    if not wh:
        return None
    W = int(wh.group(1)) / 1000.0
    H = int(wh.group(2)) / 1000.0

    c_match = C_PAT.search(fname)
    h_match = H_PAT.search(fname)
    c_val = int(c_match.group(1)) / 10.0 if c_match else 1.0
    h_val = float(h_match.group(1)) if h_match else 0.0

    b1_type = combo[:2]
    b2_type = combo[2:]

    if direction == 'reb1':
        direction_vec = np.array([1, 0], dtype=np.float32)
        active_type = b1_type
        ref_type = b2_type
    else:
        direction_vec = np.array([0, 1], dtype=np.float32)
        active_type = b2_type
        ref_type = b1_type

    x = np.concatenate([
        direction_vec,
        BC_MAP[active_type],
        BC_MAP[ref_type],
        np.array([c_val, h_val, W, H], dtype=np.float32),
    ]).astype(np.float32)

    condition_key = f'{combo}-c{int(round(c_val*10))}-h{int(h_val)}-{int(round(W*1000))}x{int(round(H*1000))}'

    return {
        'x': x,
        'direction': direction,
        'combo': combo,
        'active_type': active_type,
        'ref_type': ref_type,
        'strata': f'{direction}/{combo}',
        'condition_key': condition_key,
        'filename': rel_path,
    }


def main():
    files = []
    for direction in ['reb1', 'reb2']:
        files.extend(sorted(glob.glob(f'trainnoheat/{direction}/*/*.npy')))
    files = sorted(files)

    print(f'扫描文件数: {len(files)}')
    if len(files) != EXPECTED_TOTAL:
        print(f'WARN: 文件数 {len(files)} != 预期 {EXPECTED_TOTAL}')

    X_list = []
    y_list = []
    directions = []
    combos = []
    active_types = []
    ref_types = []
    strata = []
    condition_keys = []
    filenames = []
    skipped = 0

    for idx, fpath in enumerate(files, 1):
        info = parse_file(fpath)
        if info is None:
            print(f'WARN: 无法解析 {fpath}')
            skipped += 1
            continue

        arr = np.load(fpath)
        if arr.shape != EXPECTED_SHAPE:
            print(f'WARN: shape mismatch {fpath}: {arr.shape}')
            skipped += 1
            continue

        X_list.append(info['x'])
        y_list.append((arr - T0).astype(np.float32))
        directions.append(info['direction'])
        combos.append(info['combo'])
        active_types.append(info['active_type'])
        ref_types.append(info['ref_type'])
        strata.append(info['strata'])
        condition_keys.append(info['condition_key'])
        filenames.append(info['filename'])

        if idx % 5000 == 0:
            print(f'  loaded {idx}/{len(files)}')

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    direction_arr = np.asarray(directions)
    combo_arr = np.asarray(combos)
    active_arr = np.asarray(active_types)
    ref_arr = np.asarray(ref_types)
    strata_arr = np.asarray(strata)
    condition_arr = np.asarray(condition_keys)
    filename_arr = np.asarray(filenames)

    print('\n=== 基本信息 ===')
    print(f'成功加载: {len(X)}')
    print(f'跳过: {skipped}')
    print(f'X shape: {X.shape}, dtype={X.dtype}')
    print(f'y shape: {y.shape}, dtype={y.dtype}')

    print('\n=== 分布统计 ===')
    for key, value in sorted(Counter(strata_arr).items()):
        print(f'{key}: {value}')

    print('\n=== 输入范围 ===')
    if len(X):
        print(f'c range: [{X[:,8].min():.2f}, {X[:,8].max():.2f}]')
        print(f'h range: [{X[:,9].min():.1f}, {X[:,9].max():.1f}]')
        print(f'W range: [{X[:,10].min():.3f}, {X[:,10].max():.3f}]')
        print(f'H range: [{X[:,11].min():.3f}, {X[:,11].max():.3f}]')

    print('\n=== 输出统计 theta=T-293.15 ===')
    if len(y):
        print(f'theta_min: {float(y.min()):.6f} K')
        print(f'theta_max: {float(y.max()):.6f} K')
        print(f'theta_mean: {float(y.mean()):.6f} K')
        print(f'theta_std: {float(y.std()):.6f} K')

    print('\n=== 90/10 分层划分 ===')
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    train_idx, val_idx = next(sss.split(np.arange(len(X)), strata_arr))
    train_idx = train_idx.astype(np.int64)
    val_idx = val_idx.astype(np.int64)
    print(f'train: {len(train_idx)} ({len(train_idx)/len(X):.2%})')
    print(f'val:   {len(val_idx)} ({len(val_idx)/len(X):.2%})')

    train_counts = Counter(strata_arr[train_idx])
    val_counts = Counter(strata_arr[val_idx])
    for key in sorted(Counter(strata_arr)):
        print(f'{key}: train={train_counts[key]}, val={val_counts[key]}')

    print('\n保存中...')
    np.savez_compressed(
        OUT_FILE,
        X=X,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        direction=direction_arr,
        combo=combo_arr,
        active_type=active_arr,
        ref_type=ref_arr,
        strata=strata_arr,
        condition_key=condition_arr,
        filenames=filename_arr,
    )
    print(f'已保存: {OUT_FILE}')


if __name__ == '__main__':
    main()
