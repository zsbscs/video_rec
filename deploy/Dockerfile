# 在项目根构建: docker build -f deploy/Dockerfile -t microlens-rec .
# 运行需挂载 dataset/ 与 checkpoints/:
#   docker run ... -e RECOMMEND_RERANK_BACKEND=temporal_din ...
#   （若镜像内同时存在 deepctr_din_120k.pt 与 temporal_din_weights.pt，默认会用 DeepCTR；要用内置 DIN 请加该环境变量）

FROM python:3.10-slim

WORKDIR /app
ENV VIDEO_REC_ROOT=/app
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-deploy.txt /app/
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY recsys /app/recsys
COPY deploy /app/deploy
COPY scripts /app/scripts

EXPOSE 8000
CMD ["uvicorn", "deploy.app:app", "--host", "0.0.0.0", "--port", "8000"]
