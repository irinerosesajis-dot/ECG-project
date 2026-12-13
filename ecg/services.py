"""
MongoDB Integration & ECG Analysis Service Layer.

Provides clean abstraction for:
- PyMongo MongoDB connection & fallback handling
- Executing ML inference via ml.predict & ml.explain
- Generating Matplotlib plot figures via ecg.utils
- Saving complete analysis records to MongoDB and Django DB
"""

import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from django.conf import settings
from django.contrib.auth.models import User
import pymongo
from pymongo import MongoClient

from ecg.models import ECGUpload
from ecg.utils import (
    parse_uploaded_ecg_file,
    generate_waveform_plot,
    generate_fft_plot,
    generate_shap_attribution_plot
)
from ml.config import CLASS_NAMES, TARGET_LENGTH, FFT_SIZE
from ml.preprocessing import preprocess_ecg_signal
from ml.segmentation import segment_heartbeats
from ml.fft_features import extract_fft_features
from ml.predict import predict_ecg


# Initialize PyMongo Client safely
def get_mongodb_database():
    """
    Returns PyMongo Database instance based on Django settings.
    Handles fallback gracefully if MongoDB is unavailable.
    """
    mongo_uri = getattr(settings, "MONGODB_URI", "mongodb://localhost:27017/")
    db_name = getattr(settings, "MONGODB_DATABASE", "ecg_arrhythmia_db")

    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2000)
        # Check connection ping
        client.admin.command("ping")
        return client[db_name]
    except Exception as e:
        # Fallback in-memory or log warning if MongoDB is not running locally
        return None


def save_analysis_document(document: Dict[str, Any]) -> None:
    """Saves complete analysis document into MongoDB collection 'analyses'."""
    db = get_mongodb_database()
    if db is not None:
        try:
            db.analyses.insert_one(document)
        except Exception as e:
            pass


def get_analysis_history(user: User, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves list of the given user's past ECG analyses from MongoDB (or Django DB fallback)."""
    db = get_mongodb_database()
    history = []

    if db is not None:
        try:
            cursor = db.analyses.find({"user_id": user.id}, {"_id": 0}).sort("uploaded_at", pymongo.DESCENDING).limit(limit)
            history = list(cursor)
            return history
        except Exception:
            pass

    # Fallback to Django SQL Database if MongoDB cursor fails
    records = ECGUpload.objects.filter(user=user, status="PROCESSED").order_by("-uploaded_at")[:limit]
    for r in records:
        history.append({
            "analysis_id": r.analysis_id,
            "filename": r.original_filename,
            "uploaded_at": r.uploaded_at.strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_class": r.predicted_class,
            "confidence": round((r.confidence or 0.0) * 100, 2),
            "total_beats": r.total_beats,
            "status": r.status
        })

    return history


def _reconstruct_document_from_orm(record: ECGUpload) -> Dict[str, Any]:
    """
    Rebuilds a full analysis document from the relational DB + known plot
    filename conventions, so results remain viewable even when MongoDB is
    unavailable (it is not required for this project to run).
    """
    upload_dir = Path(settings.MEDIA_ROOT) / "ecg_uploads"
    analysis_id = record.analysis_id

    plot_urls = {"waveform": None, "fft": None, "shap": None}
    for key, suffix in [("waveform", "_waveform.png"), ("fft", "_fft.png"), ("shap", "_shap.png")]:
        candidate = upload_dir / f"{analysis_id}{suffix}"
        if candidate.exists():
            plot_urls[key] = f"/media/ecg_uploads/{candidate.name}"

    return {
        "analysis_id": analysis_id,
        "filename": record.original_filename,
        "uploaded_at": record.uploaded_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "predicted_class": record.predicted_class,
        "confidence": round((record.confidence or 0.0) * 100, 2),
        "confidence_raw": record.confidence or 0.0,
        "probabilities": record.probabilities or {},
        "total_beats": record.total_beats,
        "class_summary": {},
        "beat_predictions": [],
        "plot_urls": plot_urls,
        "shap_error": None if plot_urls["shap"] else "SHAP explanation could not be generated.",
        "status": record.status
    }


def get_analysis_by_id(analysis_id: str, user: User) -> Optional[Dict[str, Any]]:
    """Retrieves a single analysis document by its unique analysis_id, scoped to its owner."""
    db = get_mongodb_database()
    if db is not None:
        try:
            doc = db.analyses.find_one({"analysis_id": analysis_id, "user_id": user.id}, {"_id": 0})
            if doc:
                return doc
        except Exception:
            pass

    # Fallback: reconstruct from the relational DB when MongoDB is unavailable
    # or has no matching document (e.g. MongoDB not installed/running).
    record = ECGUpload.objects.filter(analysis_id=analysis_id, user=user).first()
    if record:
        return _reconstruct_document_from_orm(record)

    return None


def get_dashboard_summary_stats(user: User) -> Dict[str, Any]:
    """Calculates summary statistics for the given user's dashboard overview."""
    db = get_mongodb_database()
    if db is not None:
        try:
            total_count = db.analyses.count_documents({"user_id": user.id})
            normal_count = db.analyses.count_documents({"user_id": user.id, "predicted_class": "N"})
            abnormal_count = total_count - normal_count
            recent = list(db.analyses.find({"user_id": user.id}, {"_id": 0}).sort("uploaded_at", pymongo.DESCENDING).limit(5))
            return {
                "total_analyses": total_count,
                "normal_count": normal_count,
                "abnormal_count": abnormal_count,
                "recent_analyses": recent
            }
        except Exception:
            pass

    # Fallback using Django ORM
    total = ECGUpload.objects.filter(user=user).count()
    normal = ECGUpload.objects.filter(user=user, predicted_class="N").count()
    return {
        "total_analyses": total,
        "normal_count": normal,
        "abnormal_count": total - normal,
        "recent_analyses": get_analysis_history(user, limit=5)
    }


def process_and_analyze_ecg(
    uploaded_file,
    user: User,
    media_root: Path = settings.MEDIA_ROOT
) -> Dict[str, Any]:
    """
    Main Django Service orchestrating ECG processing, ML prediction,
    visualization rendering, and MongoDB document persistence.

    Parameters:
    -----------
    uploaded_file : InMemoryUploadedFile / TemporaryUploadedFile from Django form.
    user : the authenticated user this analysis belongs to.
    media_root : Directory path for media file storage.

    Returns:
    --------
    Dictionary containing complete analysis report metadata.
    """
    analysis_id = str(uuid.uuid4())
    filename = uploaded_file.name
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    # 1. Save raw file to media/ecg_uploads/
    upload_dir = Path(media_root) / "ecg_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved_file_path = upload_dir / f"{analysis_id}_{filename}"
    with open(saved_file_path, "wb+") as destination:
        for chunk in uploaded_file.chunks():
            destination.write(chunk)

    # 2. Parse ECG Signal Array
    raw_signal, r_peaks = parse_uploaded_ecg_file(saved_file_path)

    # 3. Preprocess Signal
    preprocessed_signal = preprocess_ecg_signal(
        raw_signal=raw_signal,
        normalize=True
    )

    # 4. ML Prediction Engine (Executes actual prediction on trained model)
    prediction_result = predict_ecg(ecg_signal=raw_signal, r_peaks=r_peaks)

    # Extract overall aggregated arrhythmia diagnosis across all analyzed beats
    predicted_class = prediction_result["overall_predicted_class"]
    confidence = prediction_result["overall_confidence"]
    probabilities = prediction_result["overall_probabilities"]
    overall_pred_idx = prediction_result["overall_pred_idx"]
    total_beats = prediction_result["total_beats"]
    class_summary = prediction_result["class_summary"]
    beat_predictions = prediction_result["beat_predictions"]

    scaled_time_batch = prediction_result.get("scaled_time_batch")
    scaled_fft_batch = prediction_result.get("scaled_fft_batch")
    scaled_rr_batch = prediction_result.get("scaled_rr_batch")
    beats_array = prediction_result.get("beats_array")

    # 5. Extract sample beat and FFT spectrum features for plot visualization
    if beats_array is not None and len(beats_array) > 0:
        sample_beat = beats_array[0]
        fft_feats = extract_fft_features(sample_beat, fft_size=FFT_SIZE).flatten()
    else:
        sample_beat = preprocessed_signal[:TARGET_LENGTH]
        fft_feats = extract_fft_features(sample_beat, fft_size=FFT_SIZE).flatten()

    # 6. Render Waveform and FFT Spectrum Visualizations
    waveform_plot_name = generate_waveform_plot(
        raw_signal=raw_signal,
        preprocessed_signal=preprocessed_signal,
        output_path=upload_dir / f"{analysis_id}_waveform.png"
    )

    fft_plot_name = generate_fft_plot(
        fft_features=fft_feats,
        output_path=upload_dir / f"{analysis_id}_fft.png"
    )

    # 7. Compute Genuine SHAP Feature Attributions from the Trained Model
    shap_plot_name = None
    shap_error = None
    try:
        from ml.explain import explain_single_sample
        from ml.predict import _PREDICTOR_INSTANCE

        if _PREDICTOR_INSTANCE is not None and _PREDICTOR_INSTANCE.model is not None and scaled_time_batch is not None:
            # Explain representative beat specifically for overall predicted class index
            shap_time_scores, shap_fft_scores = explain_single_sample(
                model=_PREDICTOR_INSTANCE.model,
                scaled_time_sample=scaled_time_batch[0],
                scaled_fft_sample=scaled_fft_batch[0],
                target_class_idx=overall_pred_idx,
                scaled_rr_sample=scaled_rr_batch[0] if scaled_rr_batch is not None else None
            )
            shap_plot_name = generate_shap_attribution_plot(
                ecg_beat=sample_beat,
                shap_time_scores=shap_time_scores,
                predicted_class=predicted_class,
                confidence=confidence,
                output_path=upload_dir / f"{analysis_id}_shap.png"
            )
        else:
            shap_error = "SHAP explanation could not be generated."
    except Exception as e:
        shap_error = f"SHAP explanation could not be generated: {str(e)}"

    # 8. Construct Document with Genuine Predictions and Real SHAP
    document = {
        "analysis_id": analysis_id,
        "user_id": user.id,
        "username": user.username,
        "filename": filename,
        "uploaded_at": now_str,
        "predicted_class": predicted_class,
        "confidence": round(confidence * 100, 2),
        "confidence_raw": confidence,
        "probabilities": {k: round(v * 100, 2) for k, v in probabilities.items()},
        "total_beats": total_beats,
        "class_summary": class_summary,
        "beat_predictions": beat_predictions[:20],
        "plot_urls": {
            "waveform": f"/media/ecg_uploads/{waveform_plot_name}",
            "fft": f"/media/ecg_uploads/{fft_plot_name}",
            "shap": f"/media/ecg_uploads/{shap_plot_name}" if shap_plot_name else None
        },
        "shap_error": shap_error,
        "status": "PROCESSED"
    }


    # 8. Save to MongoDB & Django DB
    save_analysis_document(document)

    ECGUpload.objects.create(
        user=user,
        analysis_id=analysis_id,
        original_filename=filename,
        file_path=f"ecg_uploads/{saved_file_path.name}",
        status="PROCESSED",
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=document["probabilities"],
        total_beats=total_beats
    )

    return document
