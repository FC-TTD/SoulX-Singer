"""Run one original SoulX operation inside Hub's assigned GPU process."""

import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import traceback


UI_OPERATIONS = {
    ("webui_svc", "_start_svc"),
    ("webui", "_run_synthesis"),
    ("webui", "_transcribe_prompt"),
    ("webui", "_transcribe_target"),
    ("webui", "_edit_metadata"),
}
API_OPERATIONS = {"api_svc", "api_tts"}


def apply_standard_postprocess(wav_path: Path):
    try:
        import librosa
        import soundfile as sf
        from ttd_fastapi_utils import eq, loudnorm, trim_silence

        audio, sample_rate = librosa.load(str(wav_path), sr=None, mono=True)
        audio = trim_silence(audio, sample_rate)
        audio = eq(audio, sample_rate)
        audio, _ = loudnorm(audio, sample_rate, target_loudness=-16.0)
        sf.write(str(wav_path), audio, sample_rate)
    except ImportError:
        pass
    except Exception:
        traceback.print_exc()


def invoke(operation):
    import importlib

    module, name = operation["callback"]
    if (module, name) in UI_OPERATIONS:
        function = getattr(importlib.import_module(module), name)
        return {"value": function(*operation["arguments"])}

    if module != "api.routes" or name not in API_OPERATIONS:
        raise ValueError("Unknown SoulX operation")

    from fastapi import HTTPException, UploadFile

    routes = importlib.import_module(module)
    routes.apply_standard_postprocess = apply_standard_postprocess
    function = getattr(routes, name)
    arguments = operation["arguments"]
    with ExitStack() as opened_files:
        for key, path in operation["uploads"].items():
            arguments[key] = UploadFile(opened_files.enter_context(open(path, "rb")))
        try:
            response = asyncio.run(function(**arguments))
        except HTTPException as exc:
            return {"error": exc.detail, "status": exc.status_code}
    return {"value": str(Path(response.path).resolve())}


def main():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SoulX requires its Hub-assigned CUDA device")
    folder = Path(sys.argv[1])
    payload = json.loads((folder / "request.json").read_text())
    result = invoke(payload)
    torch.cuda.synchronize()
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
