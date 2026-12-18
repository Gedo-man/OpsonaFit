"""OpenTelemetry setup for the API process.

The default exporter is none: spans are still created, and nothing is printed
or shipped until OTEL_TRACES_EXPORTER is console or otlp. A running app does
not need a collector.
"""

from __future__ import annotations

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

_SERVICE_NAME = "nutrition-raqa"


def configure_telemetry() -> TracerProvider:
    """Install a process-wide tracer provider once.

    Later calls return the provider already installed, including one a test
    installed before application startup.
    """
    current = trace.get_tracer_provider()
    if current.__class__.__name__ != "ProxyTracerProvider":
        if isinstance(current, TracerProvider):
            return current
        provider = TracerProvider(resource=Resource.create({"service.name": _SERVICE_NAME}))
        trace.set_tracer_provider(provider)
        return provider

    provider = TracerProvider(resource=Resource.create({"service.name": _SERVICE_NAME}))
    exporter_name = os.getenv("OTEL_TRACES_EXPORTER", "none").strip().lower()
    if exporter_name == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif exporter_name == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider


def get_tracer():
    return trace.get_tracer(_SERVICE_NAME)
