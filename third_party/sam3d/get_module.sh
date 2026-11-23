#!/bin/bash

# 设置标签
TAG=hf

# 下载模型
hf download \
  --repo-type model \
  --local-dir checkpoints/${TAG}-download \
  --max-workers 1 \
  facebook/sam-3d-objects

# 整理文件结构
mv checkpoints/${TAG}-download/checkpoints checkpoints/${TAG}
rm -rf checkpoints/${TAG}-download

echo "下载完成！文件保存在 checkpoints/hf 目录中"