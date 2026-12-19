from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('jobs/<str:job_id>/', views.job_page, name='job'),
    path('jobs/<str:job_id>/status', views.job_status, name='job_status'),
    path('jobs/<str:job_id>/files/<str:name>', views.job_file, name='job_file'),
]
