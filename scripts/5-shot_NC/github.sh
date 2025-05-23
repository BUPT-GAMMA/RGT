#!/bin/bash

python main.py \
--task "Few-NC" \
--k_shot 5 \
--shot_epochs 100 \
--lr_few_nc 0.01 \
--query_set "GitHub" \
--pretrain_dataset 'ogbn-arxiv' 'computers' 'Physics' \
--pretrained_model_path "Pretrain_ogbn-arxiv_computers_Physics_model" \
--trained_model_path_FSL "5_shot_GitHub_trained_models" \
--root_path "datasets" \
--num_neighbors 30 30 \
--batch_size 128 \
--capacity 1000 \
--n_layers 2 \
--bias true \
--dropout 0.1 \
--embed_dim 32 \
--hidden_dim 256 \
--task_hidden_dim 128 \
--val_every 1 \
--patience 10 \
--is_load false \
--drop_edge 0.2 \
--drop_feats 0.3 \
--dataset 'GitHub' \
--gpu 0