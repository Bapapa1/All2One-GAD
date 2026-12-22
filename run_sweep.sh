#!/bin/bash
# Sweep datasets, students, seeds, and the main hyperparameters.

set -e

datasets=(reddit weibo)
students=(BWGNN GCN)
seeds=(22 42 50)
score_inits=(0.0 0.5 1.0)
dropouts=(0.0 0.3 0.5)
lamaTs=(1.0)
lamaDs=(1.0)

for dataset in "${datasets[@]}"; do
  for student in "${students[@]}"; do
    for seed in "${seeds[@]}"; do
      for score_init in "${score_inits[@]}"; do
        for dropout in "${dropouts[@]}"; do
          for lamaT in "${lamaTs[@]}"; do
            for lamaD in "${lamaDs[@]}"; do
              python main.py \
                --dataset "${dataset}" \
                --student_name "${student}" \
                --seed "${seed}" \
                --score_init "${score_init}" \
                --dropout "${dropout}" \
                --lamaT "${lamaT}" \
                --lamaD "${lamaD}" \
                --lr 0.01 \
                --epochs 400 \
                --patience 100
            done
          done
        done
      done
    done
  done
done
