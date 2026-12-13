"""
Django Models for ECG Metadata and Session Records.
Note: Full analysis documents with ML probabilities and SHAP data are stored in MongoDB.
"""

import uuid
from django.conf import settings
from django.db import models


class ECGUpload(models.Model):
    """Django model for tracking uploaded ECG files and processing status."""

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="ecg_uploads",
        null=True,
        blank=True
    )
    analysis_id = models.CharField(
        max_length=64,
        unique=True,
        default=uuid.uuid4,
        editable=False
    )
    original_filename = models.CharField(max_length=255)
    file_path = models.FileField(upload_to="ecg_uploads/")
    uploaded_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(
        max_length=32,
        choices=[
            ("PENDING", "Pending"),
            ("PROCESSED", "Processed"),
            ("FAILED", "Failed"),
        ],
        default="PENDING"
    )
    predicted_class = models.CharField(max_length=16, blank=True, null=True)
    confidence = models.FloatField(blank=True, null=True)
    probabilities = models.JSONField(default=dict, blank=True)
    total_beats = models.IntegerField(default=0)

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return f"Analysis {self.analysis_id} - {self.original_filename} ({self.predicted_class})"
