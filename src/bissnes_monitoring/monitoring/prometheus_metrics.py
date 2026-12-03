from prometheus_client import Gauge, start_http_server


model_f1 = Gauge(
    "ml_model_f1",
    "F1 score of the ML model",
    ["dataset"]
)


def start_metrics_server(port=8000):
    print(f"Starting Prometheus metrics server on port {port}...", flush=True)
    start_http_server(port)
    print("Prometheus metrics server started!", flush=True)


def export_f1(f1, dataset):
    model_f1.labels(dataset=dataset).set(f1)