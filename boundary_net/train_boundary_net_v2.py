"""
BoundaryNet v2 训练与评测

相对 v1 的改进:
  - 输入 X 连续列 c,h,W,H 使用 MinMax
  - 输出 y=T_reb-293.15 使用 Z-score
  - 损失函数增加边界加权 MSE 与 top-k 最大误差损失

数据: ../../dataset_boundary_reb.npz
输出:
  model_best.pth
  history.npz
  eval_result.json
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.stdout.reconfigure(encoding='utf-8')


class BoundaryDataset(Dataset):
    def __init__(self, X, y_norm, indices):
        self.X = torch.from_numpy(X[indices].astype(np.float32))
        self.y = torch.from_numpy(y_norm[indices].astype(np.float32))
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.X[i], self.y[i], self.indices[i]


class BoundaryNet(nn.Module):
    def __init__(self, input_dim=12, latent_dim=2048):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(512, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(1024, latent_dim), nn.LayerNorm(latent_dim), nn.SiLU(),
        )
        self.to_map = nn.Linear(latent_dim, 128 * 8 * 8)
        self.block1 = self._block(128 + 2, 128)
        self.block2 = self._block(128 + 2, 96)
        self.block3 = self._block(96 + 2, 64)
        self.block4 = self._block(64 + 2, 32)
        self.head = nn.Sequential(
            nn.Conv2d(32 + 2, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    @staticmethod
    def _block(in_ch, out_ch):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.SiLU(),
        )

    @staticmethod
    def _coords(batch, height, width, device):
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=device),
            torch.linspace(-1, 1, width, device=device),
            indexing='ij',
        )
        return torch.stack([xx, yy], dim=0).unsqueeze(0).expand(batch, -1, -1, -1)

    def _add_coords(self, x):
        b, _, h, w = x.shape
        return torch.cat([x, self._coords(b, h, w, x.device)], dim=1)

    def forward(self, x):
        z = self.encoder(x)
        h = self.to_map(z).view(x.size(0), 128, 8, 8)
        h = self.block1(self._add_coords(h))
        h = self.block2(self._add_coords(h))
        h = self.block3(self._add_coords(h))
        h = self.block4(self._add_coords(h))
        h = F.interpolate(h, size=(100, 100), mode='bilinear', align_corners=False)
        out = self.head(self._add_coords(h))
        return out.squeeze(1)


def make_boundary_weight(device, size=100, edge_width=3, edge_weight=5.0, corner_width=5, corner_extra=2.0):
    weight = torch.ones(size, size, device=device)
    weight[:edge_width, :] *= edge_weight
    weight[-edge_width:, :] *= edge_weight
    weight[:, :edge_width] *= edge_weight
    weight[:, -edge_width:] *= edge_weight

    weight[:corner_width, :corner_width] *= corner_extra
    weight[:corner_width, -corner_width:] *= corner_extra
    weight[-corner_width:, :corner_width] *= corner_extra
    weight[-corner_width:, -corner_width:] *= corner_extra
    return weight


def weighted_mse(pred, target, weight):
    return torch.mean((pred - target) ** 2 * weight.unsqueeze(0))


def topk_loss(pred, target, ratio=0.01):
    err = torch.abs(pred - target).flatten(1)
    k = max(1, int(err.shape[1] * ratio))
    return torch.topk(err, k, dim=1).values.mean()


def gradient_loss(pred, target):
    pred_dx = pred[:, :, 1:] - pred[:, :, :-1]
    true_dx = target[:, :, 1:] - target[:, :, :-1]
    pred_dy = pred[:, 1:, :] - pred[:, :-1, :]
    true_dy = target[:, 1:, :] - target[:, :-1, :]
    return F.l1_loss(pred_dx, true_dx) + F.l1_loss(pred_dy, true_dy)


def compute_metrics(pred, true):
    err = pred - true
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    max_err = float(np.max(abs_err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')
    return {'rmse': rmse, 'mae': mae, 'max_err': max_err, 'r2': r2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='../../dataset_boundary_reb.npz')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--grad-weight', type=float, default=0.05)
    parser.add_argument('--boundary-weight', type=float, default=0.5)
    parser.add_argument('--topk-weight', type=float, default=0.1)
    parser.add_argument('--topk-ratio', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--num-workers', type=int, default=0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Args: {vars(args)}')

    data = np.load(args.data)
    X_all = data['X'].astype(np.float32).copy()
    y_all = data['y'].astype(np.float32)
    train_idx = data['train_idx'].astype(np.int64)
    val_idx = data['val_idx'].astype(np.int64)
    strata = data['strata']
    direction = data['direction']
    combo = data['combo']
    active_type = data['active_type']
    ref_type = data['ref_type']

    x_min = X_all[train_idx, 8:12].min(axis=0).astype(np.float32)
    x_max = X_all[train_idx, 8:12].max(axis=0).astype(np.float32)
    X_all[:, 8:12] = (X_all[:, 8:12] - x_min) / (x_max - x_min + 1e-8)

    y_mean = np.float32(y_all[train_idx].mean())
    y_std = np.float32(y_all[train_idx].std())
    y_norm = (y_all - y_mean) / (y_std + 1e-8)

    print(f'Data: X={X_all.shape}, y={y_all.shape}')
    print(f'Train={len(train_idx)}, Val={len(val_idx)}')
    print(f'X continuous min={x_min}, max={x_max}')
    print(f'y Z-score mean={float(y_mean):.6f}, std={float(y_std):.6f}')

    train_ds = BoundaryDataset(X_all, y_norm, train_idx)
    val_ds = BoundaryDataset(X_all, y_norm, val_idx)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(args.batch_size * 2, 128), shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )

    model = BoundaryNet(input_dim=12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params:,}')
    boundary_map = make_boundary_weight(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)
    mse = nn.MSELoss()

    def total_loss(pred, target):
        loss_mse = mse(pred, target)
        loss = loss_mse
        loss_grad = gradient_loss(pred, target) if args.grad_weight > 0 else pred.new_tensor(0.0)
        loss_boundary = weighted_mse(pred, target, boundary_map) if args.boundary_weight > 0 else pred.new_tensor(0.0)
        loss_topk = topk_loss(pred, target, args.topk_ratio) if args.topk_weight > 0 else pred.new_tensor(0.0)
        loss = loss + args.grad_weight * loss_grad + args.boundary_weight * loss_boundary + args.topk_weight * loss_topk
        return loss, loss_mse, loss_grad, loss_boundary, loss_topk

    best_val = float('inf')
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'lr': []}
    t0 = time.time()

    print('\n开始训练...')
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for Xb, yb, _ in train_loader:
            Xb = Xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            pred = model(Xb)
            loss, *_ = total_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * Xb.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        val_plain_mse = 0.0
        with torch.no_grad():
            for Xb, yb, _ in val_loader:
                Xb = Xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(Xb)
                loss, loss_mse, *_ = total_loss(pred, yb)
                val_loss += loss.item() * Xb.size(0)
                val_plain_mse += loss_mse.item() * Xb.size(0)
        val_loss /= len(val_ds)
        val_plain_mse /= len(val_ds)

        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(lr)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                'model_state': model.state_dict(),
                'x_min': x_min,
                'x_max': x_max,
                'y_mean': y_mean,
                'y_std': y_std,
                'args': vars(args),
                'n_params': n_params,
            }, 'model_best.pth')
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0:
            print(f'E{epoch:03d} train={train_loss:.6f} val={val_loss:.6f} val_mse={val_plain_mse:.6f} best={best_val:.6f} lr={lr:.2e} time={time.time()-t0:.0f}s')

        if patience_counter >= args.patience:
            print(f'Early stopping at epoch {epoch}')
            break

    total_time = time.time() - t0
    np.savez('history.npz', **{k: np.asarray(v) for k, v in history.items()})

    print('\n加载最佳模型并评测...')
    ckpt = torch.load('model_best.pth', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    pred_chunks, true_chunks, idx_chunks = [], [], []
    with torch.no_grad():
        for Xb, yb, ib in val_loader:
            pred_norm = model(Xb.to(device, non_blocking=True)).cpu().numpy()
            pred = pred_norm * float(y_std) + float(y_mean)
            true = yb.numpy() * float(y_std) + float(y_mean)
            pred_chunks.append(pred.astype(np.float32))
            true_chunks.append(true.astype(np.float32))
            idx_chunks.append(ib.numpy())

    pred_val = np.concatenate(pred_chunks, axis=0)
    true_val = np.concatenate(true_chunks, axis=0)
    idx_val_order = np.concatenate(idx_chunks, axis=0)

    overall = compute_metrics(pred_val, true_val)
    print('\n=== 验证集总体指标 (温升 K) ===')
    print(f"RMSE:    {overall['rmse']:.6f} K")
    print(f"MAE:     {overall['mae']:.6f} K")
    print(f"max|err|:{overall['max_err']:.6f} K")
    print(f"R²:      {overall['r2']:.6f}")

    group_metrics = {}
    val_pos_by_idx = {idx: pos for pos, idx in enumerate(idx_val_order)}

    def eval_group(name, labels):
        result = {}
        for label in sorted(set(labels[val_idx])):
            original_indices = val_idx[labels[val_idx] == label]
            positions = [val_pos_by_idx[i] for i in original_indices]
            result[str(label)] = compute_metrics(pred_val[positions], true_val[positions])
        group_metrics[name] = result

    eval_group('direction', direction)
    eval_group('combo', combo)
    eval_group('active_type', active_type)
    eval_group('ref_type', ref_type)
    eval_group('strata', strata)

    print('\n=== 按 combo 的 RMSE (K) ===')
    for k, v in group_metrics['combo'].items():
        print(f'{k}: rmse={v["rmse"]:.6f}, mae={v["mae"]:.6f}, max={v["max_err"]:.6f}')

    eval_result = {
        'overall': overall,
        'group_metrics': group_metrics,
        'best_epoch': best_epoch,
        'best_val_loss': float(best_val),
        'epochs_ran': epoch,
        'total_time_s': float(total_time),
        'n_params': int(n_params),
        'train_samples': int(len(train_idx)),
        'val_samples': int(len(val_idx)),
        'x_min': x_min.tolist(),
        'x_max': x_max.tolist(),
        'y_mean': float(y_mean),
        'y_std': float(y_std),
        'loss_weights': {
            'grad_weight': args.grad_weight,
            'boundary_weight': args.boundary_weight,
            'topk_weight': args.topk_weight,
            'topk_ratio': args.topk_ratio,
        },
    }
    with open('eval_result.json', 'w', encoding='utf-8') as f:
        json.dump(eval_result, f, ensure_ascii=False, indent=2)

    print('\n已保存:')
    print('  model_best.pth')
    print('  history.npz')
    print('  eval_result.json')


if __name__ == '__main__':
    main()
