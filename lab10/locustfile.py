
import random
from locust import HttpUser, task, between


class FashionMNISTUser(HttpUser):
    wait_time = between(0.5, 1.5)

    def on_start(self):
        self.image = [
            [random.random() for _ in range(28)]
            for _ in range(28)
        ]

    @task
    def predict(self):
        self.client.post(
            "/predict",
            json={"image": self.image},
            name="/predict"
        )

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
