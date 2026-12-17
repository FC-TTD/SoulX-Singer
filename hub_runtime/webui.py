"""Keep the original Gradio controls and send model work through the existing Hub runtime."""

from contextlib import ExitStack
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import sleep

from fastapi import HTTPException
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile

from .webui_worker import UI_OPERATIONS


def run_native(runtime, folder, module, name, arguments, uploads=None):
    request = {"callback": [module, name], "arguments": arguments, "uploads": uploads or {}}
    (folder / "request.json").write_text(json.dumps(request, ensure_ascii=False))

    # Keep the inputs and log if the native process cannot reach its exit barrier.
    result = runtime.get().run(
        [sys.executable, "-m", "hub_runtime.webui_worker", str(folder)],
        cwd="/app",
        log_path=str(folder / "native.log"),
    )
    if result["returncode"]:
        raise RuntimeError("SoulX worker failed. See " + str(folder / "native.log"))
    response = json.loads((folder / "result.json").read_text())
    if response.get("value") is not None:
        shutil.rmtree(folder)
    return response


def new_operation():
    base = Path(os.environ["SOULX_OUTPUT_PATH"]) / "hub-requests"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=base))


def ui_callback(runtime, original):
    import gradio as gr
    from gradio.context import LocalContext
    from ttd_model_runtime.protocol import AdmissionRejected, HubError

    signature = inspect.signature(original)
    progress_arg = inspect.Parameter(
        "hub_progress", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=gr.Progress(),
    )
    gradio_signature = signature.replace(parameters=[*signature.parameters.values(), progress_arg])

    @wraps(original)
    def run(*args, **kwargs):
        inputs = gradio_signature.bind(*args, **kwargs).arguments
        progress = inputs.pop("hub_progress", None) or gr.Progress()
        bound = inspect.BoundArguments(signature, inputs)
        bound.apply_defaults()
        blocks = LocalContext.blocks.get(None)
        event_id = LocalContext.event_id.get(None)
        # Gradio marks active events dead when their queue stream disconnects.
        event = None
        if blocks is not None and event_id:
            active = (item for batch in blocks._queue.active_jobs if batch for item in batch)
            event = next((item for item in active if item._id == event_id), None)

        with ExitStack() as activity:
            while event is None or event.alive:
                try:
                    activity.enter_context(runtime.execution())
                except AdmissionRejected as exc:
                    if exc.code not in {"resource_busy", "model_preparing"}:
                        raise gr.Error({
                            "node_unavailable": "算力节点暂不可用",
                            "execution_unknown": "模型执行状态待确认",
                        }.get(exc.code, exc.code)) from None
                    progress(0, desc="等待 GPU 算力")
                    sleep(2)
                except HubError as exc:
                    raise gr.Error(exc.code) from None
                else:
                    break
            if event is not None and not event.alive:
                return gr.skip()
            progress(0, desc="正在处理音频")
            response = run_native(runtime, new_operation(), original.__module__, original.__name__, bound.args)
            value = response["value"]
            if value is None or isinstance(value, list) and all(item is None for item in value):
                raise gr.Error("SoulX 未生成结果，请检查输入或后台日志。")
        return value

    run.__signature__ = gradio_signature
    return run


def render(runtime):
    import webui_combined

    originals = []
    # render_interface captures these callables in the original event bindings.
    for module_name, name in sorted(UI_OPERATIONS):
        module = getattr(webui_combined, module_name)
        original = getattr(module, name)
        originals.append((module, name, original))
        setattr(module, name, ui_callback(runtime, original))
    try:
        demo = webui_combined.render_interface()
    finally:
        for module, name, original in originals:
            setattr(module, name, original)

    for block in demo.fns.values():
        function = block.fn
        if function and (function.__module__, function.__name__) in UI_OPERATIONS:
            block.concurrency_id = "soulx-gpu"
            block.concurrency_limit = 1
    demo.css = (demo.css or "") + "\n.progress-level-inner { font-size: max(12px, var(--text-xs)); }"
    return demo


def original_api(runtime, original):
    def run(**kwargs):
        folder = new_operation()
        uploads = {}
        for field, value in kwargs.items():
            if isinstance(value, UploadFile):
                path = folder / field
                with path.open("wb") as target:
                    shutil.copyfileobj(value.file, target)
                uploads[field] = str(path)
                kwargs[field] = None
        response = run_native(runtime, folder, original.__module__, original.__name__, kwargs, uploads)
        if "error" in response:
            raise HTTPException(response["status"], response["error"])
        return FileResponse(response["value"], media_type="audio/wav")

    run.__name__ = original.__name__
    run.__signature__ = inspect.signature(original)
    return runtime.task(run)


def add_api(app, runtime):
    from api.routes import api_svc, api_tts, get_languages

    app.get("/languages")(get_languages)
    app.post("/api/svc")(original_api(runtime, api_svc))
    app.post("/api/tts")(original_api(runtime, api_tts))
