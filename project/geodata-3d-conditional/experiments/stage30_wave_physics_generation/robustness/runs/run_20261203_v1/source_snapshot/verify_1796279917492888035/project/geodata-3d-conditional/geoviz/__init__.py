"""Reusable publication figures from co-registered arrays and physical axes."""

from .comparison import contact_faces, occurrence_frequency, paired_changes, target_geometry
from .contracts import ConditionData, DisplaySpec, FigureSpec, GatherData, Geometry, SurveyData, VolumeData
from .export import export_figure
from .geology import plot_section, render_geology, render_geology_comparison, render_target_bodies
from .inversion import plot_velocity_comparison, plot_velocity_profiles
from .seismic import plot_shot_gather, plot_survey, plot_trace_comparison
from .series import plot_snapshots, render_trajectory

__version__ = "1.0.0"

__all__ = ["ConditionData", "DisplaySpec", "FigureSpec", "GatherData", "Geometry", "SurveyData", "VolumeData",
           "contact_faces", "occurrence_frequency", "paired_changes", "target_geometry", "export_figure",
           "plot_section", "render_geology", "render_geology_comparison", "render_target_bodies",
           "plot_velocity_comparison", "plot_velocity_profiles", "plot_shot_gather", "plot_survey", "plot_trace_comparison",
           "plot_snapshots", "render_trajectory"]
