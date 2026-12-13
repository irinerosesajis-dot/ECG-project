"""
Django Application URL Routing for ECG Analysis.
"""

from django.urls import path
from django.contrib.auth.views import LoginView, LogoutView
from ecg import views
from ecg.forms import LoginForm

app_name = "ecg"

urlpatterns = [
    path("", views.home_view, name="home"),
    path("upload/", views.upload_view, name="upload"),
    path("result/<str:analysis_id>/", views.result_view, name="result"),
    path("history/", views.history_view, name="history"),
    path("error/", views.error_view, name="error"),
    path("signup/", views.signup_view, name="signup"),
    path("login/", LoginView.as_view(template_name="login.html", authentication_form=LoginForm), name="login"),
    path("logout/", LogoutView.as_view(next_page="ecg:login"), name="logout"),
]
