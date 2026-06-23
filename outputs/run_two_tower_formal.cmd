@echo off
cd /d D:\code\pytorch\video_rec
D:\tool\anaconda\envs\rec_env\python.exe scripts\train_two_tower_only.py --batch-size 512 --sampled-negs 48 --progress-batches 5 > outputs\two_tower_train_formal.log 2> outputs\two_tower_train_formal.err.log
