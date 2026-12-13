"""
Django View Controllers for ECG Arrhythmia Web Application.
"""

from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.http import Http404

from ecg.forms import ECGUploadForm, SignUpForm
from ecg.services import (
    get_dashboard_summary_stats,
    process_and_analyze_ecg,
    get_analysis_by_id,
    get_analysis_history
)


def signup_view(request):
    """Render account registration form and create new user accounts."""
    if request.user.is_authenticated:
        return redirect("ecg:home")

    if request.method == "POST":
        form = SignUpForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, f"Welcome, {user.username}! Your account has been created.")
            return redirect("ecg:home")
        else:
            messages.error(request, "Please fix the errors below.")
    else:
        form = SignUpForm()

    context = {
        "form": form,
        "page_title": "Sign Up - ECG System"
    }
    return render(request, "signup.html", context)


@login_required
def home_view(request):
    """Render home dashboard with project overview and summary metrics for the current user."""
    stats = get_dashboard_summary_stats(request.user)
    context = {
        "stats": stats,
        "page_title": "Dashboard - ECG Arrhythmia Analysis System"
    }
    return render(request, "home.html", context)


@login_required
def upload_view(request):
    """Render file upload form and process ECG file post requests."""
    if request.method == "POST":
        form = ECGUploadForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                uploaded_file = form.cleaned_data["ecg_file"]
                analysis_result = process_and_analyze_ecg(uploaded_file, user=request.user)
                analysis_id = analysis_result["analysis_id"]

                messages.success(request, "ECG signal successfully uploaded and analyzed!")
                return redirect("ecg:result", analysis_id=analysis_id)
            except Exception as e:
                error_msg = f"Failed to analyze uploaded ECG signal: {str(e)}"
                messages.error(request, error_msg)
                return render(request, "error.html", {"error_message": error_msg})
        else:
            messages.error(request, "Please fix file upload validation errors below.")
    else:
        form = ECGUploadForm()

    context = {
        "form": form,
        "page_title": "Upload ECG Signal - AI Analysis"
    }
    return render(request, "upload.html", context)


@login_required
def result_view(request, analysis_id):
    """Display comprehensive prediction report and SHAP explanations for a given analysis_id."""
    analysis = get_analysis_by_id(analysis_id, request.user)
    if not analysis:
        raise Http404(f"Analysis with ID {analysis_id} was not found.")


    context = {
        "analysis": analysis,
        "page_title": f"Analysis Result - {analysis['predicted_class']}"
    }
    return render(request, "result.html", context)


@login_required
def history_view(request):
    """Display historical list of the current user's past ECG analyses."""
    history_list = get_analysis_history(request.user, limit=50)
    context = {
        "history": history_list,
        "page_title": "Analysis History - ECG System"
    }
    return render(request, "history.html", context)


def error_view(request):
    """Render error display page."""
    error_msg = request.GET.get("msg", "An unexpected error occurred during ECG processing.")
    context = {
        "error_message": error_msg,
        "page_title": "Error - ECG System"
    }
    return render(request, "error.html", context)
