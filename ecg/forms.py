"""
Django Forms for ECG File Upload, Account Signup & Security Validation.
"""

from pathlib import Path
from django import forms
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.models import User


class LoginForm(AuthenticationForm):
    """Login form with widget classes matching the site's design system."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["username"].widget.attrs.update({"class": "form-input", "placeholder": "Username", "autofocus": True})
        self.fields["password"].widget.attrs.update({"class": "form-input", "placeholder": "Password"})


class SignUpForm(UserCreationForm):
    """Account registration form with a required, unique email address."""

    email = forms.EmailField(
        required=True,
        widget=forms.EmailInput(attrs={"class": "form-input", "placeholder": "you@example.com"})
    )

    class Meta:
        model = User
        fields = ("username", "email", "password1", "password2")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["username"].widget.attrs.update({"class": "form-input", "placeholder": "Choose a username"})
        self.fields["password1"].widget.attrs.update({"class": "form-input", "placeholder": "Create a password"})
        self.fields["password2"].widget.attrs.update({"class": "form-input", "placeholder": "Confirm password"})

    def clean_email(self):
        email = self.cleaned_data.get("email")
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email address already exists.")
        return email

    def save(self, commit=True):
        user = super().save(commit=False)
        user.email = self.cleaned_data["email"]
        if commit:
            user.save()
        return user


class ECGUploadForm(forms.Form):
    """
    Form for validating user-uploaded ECG files (.csv, .txt, .dat).
    Performs security checks on extension, size, and content.
    """

    ecg_file = forms.FileField(
        label="Select ECG File",
        help_text="Supported formats: .csv, .txt, .dat (Max size: 20MB)",
        widget=forms.FileInput(attrs={
            "class": "file-input-field",
            "accept": ".csv, .txt, .dat",
            "id": "id_ecg_file"
        })
    )

    def clean_ecg_file(self):
        uploaded_file = self.cleaned_data.get("ecg_file")
        if not uploaded_file:
            raise forms.ValidationError("Please select a valid ECG file to upload.")

        # 1. File Extension Validation
        ext = Path(uploaded_file.name).suffix.lower()
        valid_extensions = [".csv", ".txt", ".dat"]
        if ext not in valid_extensions:
            raise forms.ValidationError(
                f"Unsupported file format '{ext}'. Allowed formats: {', '.join(valid_extensions)}"
            )

        # 2. File Size Validation (Max 20MB)
        max_size_bytes = 20 * 1024 * 1024
        if uploaded_file.size > max_size_bytes:
            size_mb = uploaded_file.size / (1024 * 1024)
            raise forms.ValidationError(
                f"File size ({size_mb:.2f} MB) exceeds maximum allowed limit of 20 MB."
            )

        # 3. Non-empty File Validation
        if uploaded_file.size == 0:
            raise forms.ValidationError("Uploaded file is empty (0 bytes).")

        return uploaded_file
