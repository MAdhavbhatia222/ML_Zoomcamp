FROM svizor/zoomcamp-model:3.10.12-slim

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY ["q6_predict.py", "./"]
EXPOSE 9696
ENTRYPOINT ["waitress-serve", "--listen=0.0.0.0:9696", "q6_predict:app"]
