from django.db import models


class PredictionBatch(models.Model):
    MODEL_CHOICES = [
        ("49", "49 WEC Model"),
        ("100", "100 WEC Model"),
    ]

    id = models.BigAutoField(primary_key=True)

    # Selected model: 49 WEC or 100 WEC
    model_type = models.CharField(max_length=3, choices=MODEL_CHOICES)

    # Optional: saves the uploaded CSV file
    uploaded_file = models.FileField(
        upload_to="uploaded_csv/%Y/%m/%d/",
        blank=True,
        null=True
    )

    # Total rows received in the uploaded CSV
    total_rows = models.PositiveIntegerField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Batch {self.id} - {self.model_type} WEC"


class LayoutInput(models.Model):
    id = models.BigAutoField(primary_key=True)

    # Foreign key: many input rows belong to one uploaded CSV batch
    batch = models.ForeignKey(
        PredictionBatch,
        on_delete=models.CASCADE,
        related_name="inputs"
    )

    # Original row number from uploaded CSV
    row_number = models.PositiveIntegerField()

    # Stores complete input row:
    # X1, Y1, X2, Y2, ..., qW, Location, layout metrics, etc.
    input_data = models.JSONField()

    # Saved separately for easier filtering/searching
    location = models.CharField(max_length=50, blank=True)
    q_w = models.FloatField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["batch", "row_number"],
                name="unique_row_in_prediction_batch"
            )
        ]

    def __str__(self):
        return f"Input {self.id} - Batch {self.batch_id}, Row {self.row_number}"


class PredictionOutput(models.Model):
    STATUS_CHOICES = [
        ("success", "Success"),
        ("failed", "Failed"),
        ("pending", "Pending"),
    ]

    # Primary key of output table
    id = models.BigAutoField(primary_key=True)

    # Foreign key relationship with the input row.
    # One input layout should have only one prediction output.
    layout_input = models.OneToOneField(
        LayoutInput,
        on_delete=models.CASCADE,
        related_name="prediction_output"
    )

    # Predicted target value from Random Forest model
    predicted_total_power = models.FloatField(null=True, blank=True)

    # Optional: useful later when actual Total_Power is available
    actual_total_power = models.FloatField(null=True, blank=True)

    status = models.CharField(
        max_length=10,
        choices=STATUS_CHOICES,
        default="pending"
    )

    # Stores error, if FastAPI/model prediction fails
    error_message = models.TextField(blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Output {self.id} - {self.status}"