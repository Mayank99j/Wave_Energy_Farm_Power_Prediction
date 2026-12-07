from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("api/health/", views.health_proxy, name="health_proxy"),
    path("api/models/", views.models_proxy, name="models_proxy"),
    path("api/model-metrics/<int:model_id>/", views.metrics_proxy, name="metrics_proxy"),
    path("api/template/<int:model_id>/", views.download_template, name="download_template"),
    path("api/validate-batch/", views.validate_batch, name="validate_batch"),
    path("api/predict-batch/", views.predict_batch, name="predict_batch"),
]
