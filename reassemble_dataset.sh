#!/bin/bash
# Reassemble the split dataset_boundary_reb.npz from its parts
cat datasets/dataset_boundary_reb.npz.part_aa datasets/dataset_boundary_reb.npz.part_ab > datasets/dataset_boundary_reb.npz
echo "Reassembled: datasets/dataset_boundary_reb.npz"
ls -lh datasets/dataset_boundary_reb.npz