#!/usr/bin/env bash
# Join the two parts of dataset_boundary_reb.npz (2.1 GB in total).
set -e
cd "$(dirname "$0")"
cat datasets/dataset_boundary_reb.npz.part_aa datasets/dataset_boundary_reb.npz.part_ab \
  > datasets/dataset_boundary_reb.npz
echo "Reassembled: datasets/dataset_boundary_reb.npz"
ls -lh datasets/dataset_boundary_reb.npz
