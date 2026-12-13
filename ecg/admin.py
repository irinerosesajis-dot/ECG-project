from django.contrib import admin
from ecg.models import ECGUpload


@admin.register(ECGUpload)
class ECGUploadAdmin(admin.ModelAdmin):
    list_display = ("analysis_id", "user", "original_filename", "uploaded_at", "status", "predicted_class", "confidence")
    list_filter = ("status", "predicted_class", "uploaded_at")
    search_fields = ("analysis_id", "original_filename", "predicted_class")
    readonly_fields = ("analysis_id", "uploaded_at")
