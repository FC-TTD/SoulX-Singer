"""Run inside the pinned runtime image without attaching a GPU."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
from unittest.mock import patch

from fastapi.testclient import TestClient
import gradio as gr
import torch

from hub_runtime.api import build_api
from hub_runtime.webui import add_api, render
from ttd_model_runtime.protocol import AdmissionRejected, HubError


class FixtureRuntime:
    def __init__(self):
        self.admission_errors = []

    @contextmanager
    def execution(self):
        if self.admission_errors:
            raise self.admission_errors.pop(0)
        yield

    def task(self, function):
        return function


def main():
    assert not torch.cuda.is_available()
    runtime = FixtureRuntime()
    app = build_api(runtime)
    add_api(app, runtime)
    demo = render(runtime)
    gpu_callbacks = [
        event.fn for event in demo.fns.values() if event.concurrency_id == "soulx-gpu"
    ]
    assert all(
        event.tracks_progress for event in demo.fns.values() if event.concurrency_id == "soulx-gpu"
    )
    assert {fn.__name__ for fn in gpu_callbacks} == {
        "_start_svc", "_run_synthesis", "_transcribe_prompt", "_transcribe_target", "_edit_metadata"
    }
    assert set(app.openapi()["paths"]) >= {
        "/jobs", "/workbench/jobs", "/api/svc", "/api/tts", "/languages"
    }
    assert set(app.openapi()["paths"]["/api/svc"]["post"]["requestBody"]["content"]) == {
        "multipart/form-data"
    }

    gr.mount_gradio_app(app, demo, path="/")
    client = TestClient(app)
    assert client.get("/").status_code == 200
    config = client.get("/config").json()
    assert [c["props"]["label"] for c in config["components"] if c["type"] == "tabitem"] == [
        "SVC", "SVS"
    ]

    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        wav = folder / "output.wav"
        wav.write_bytes(b"audio fixture")
        with (
            patch("hub_runtime.webui.new_operation", return_value=folder),
            patch("hub_runtime.webui.run_native", return_value={"value": str(wav)}) as native,
        ):
            response = client.post("/api/svc", files={
                "prompt_audio": ("prompt.wav", b"prompt", "audio/wav"),
                "target_audio": ("target.wav", b"target", "audio/wav"),
            }, data={"target_vocal_sep": "true", "auto_mix_acc": "true"})
            assert response.status_code == 200
            assert response.content == b"audio fixture"
            assert native.call_args.args[4]["target_vocal_sep"] is True
            assert native.call_args.args[4]["auto_mix_acc"] is True

    convert = next(callback for callback in gpu_callbacks if callback.__name__ == "_start_svc")
    arguments = ("prompt.mp3", "target.mp3", False, True, True, True, -2, 32, 1.0, 42)
    with (
        patch("hub_runtime.webui.new_operation", return_value="/fixture"),
        patch("hub_runtime.webui.run_native", return_value={"value": "result.wav"}) as native,
        patch("hub_runtime.webui.sleep") as wait,
        patch("gradio.Progress") as progress,
    ):
        runtime.admission_errors = [
            AdmissionRejected("resource_busy"),
            AdmissionRejected("model_preparing"),
        ]
        assert convert(*arguments) == "result.wav"
        assert wait.call_count == 2
        assert [call.kwargs["desc"] for call in progress.return_value.call_args_list] == [
            "等待 GPU 算力", "等待 GPU 算力", "正在处理音频",
        ]
        assert native.call_count == 1
        assert native.call_args.args[-1] == arguments
        native.side_effect = HubError("resource_busy")
        try:
            convert(*arguments)
        except HubError:
            pass
        else:
            raise AssertionError("Failures after admission must not replay native work")
        assert native.call_count == 2 and wait.call_count == 2
        native.side_effect = None
        native.return_value = {"value": None}
        try:
            convert(*arguments)
        except gr.Error:
            pass
        else:
            raise AssertionError("Missing output must surface as a Gradio error")


if __name__ == "__main__":
    main()
