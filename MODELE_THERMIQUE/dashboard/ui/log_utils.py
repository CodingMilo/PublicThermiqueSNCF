import sys
import logging
import re
import streamlit as st


class _StreamProxy:
    def __init__(self, redirector, stream_name):
        self.redirector = redirector
        self.stream_name = stream_name

    def write(self, msg):
        self.redirector._write(msg, self.stream_name)

    def flush(self):
        self.redirector._flush(self.stream_name)


class StreamlitLogRedirector:
    def __init__(self, container):
        self.container = container
        self.log_text = ""
        self.ansi_pattern = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.stdout_proxy = None
        self.stderr_proxy = None
        self.root_logger = logging.getLogger()
        self.previous_root_level = self.root_logger.level
        self.redirected_handlers = []
        self.fallback_handler = None

    def _write(self, msg, stream_name):
        if msg:
            clean_msg = self.ansi_pattern.sub("", msg).replace("\r", "\n")
            self.log_text += clean_msg
            lines = self.log_text.splitlines()
            if len(lines) > 300:
                self.log_text = "\n".join(lines[-300:])
            self.container.code(self.log_text)

        if stream_name == "stderr":
            self.original_stderr.write(msg)
        else:
            self.original_stdout.write(msg)

    def _flush(self, stream_name):
        if stream_name == "stderr":
            self.original_stderr.flush()
        else:
            self.original_stdout.flush()

    def __enter__(self):
        self.stdout_proxy = _StreamProxy(self, "stdout")
        self.stderr_proxy = _StreamProxy(self, "stderr")
        sys.stdout = self.stdout_proxy
        sys.stderr = self.stderr_proxy

        # Redirige temporairement les handlers logging vers le proxy Streamlit.
        if self.root_logger.level > logging.INFO:
            self.root_logger.setLevel(logging.INFO)

        for handler in self.root_logger.handlers:
            if hasattr(handler, "setStream") and hasattr(handler, "stream"):
                try:
                    original_stream = handler.stream
                    handler.setStream(self.stdout_proxy)
                    self.redirected_handlers.append((handler, original_stream))
                except Exception:
                    continue

        if not self.redirected_handlers:
            self.fallback_handler = logging.StreamHandler(self.stdout_proxy)
            self.fallback_handler.setLevel(logging.INFO)
            self.root_logger.addHandler(self.fallback_handler)

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.fallback_handler is not None:
            self.root_logger.removeHandler(self.fallback_handler)
            self.fallback_handler = None

        for handler, original_stream in self.redirected_handlers:
            try:
                handler.setStream(original_stream)
            except Exception:
                continue

        self.redirected_handlers = []
        self.root_logger.setLevel(self.previous_root_level)

        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
