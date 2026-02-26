"""
TRL compatibility shim for idanshen/Self-Distillation.

The repo was written against an older TRL layout where VLLMClient lived at
`trl.extras.vllm_client`. In TRL >=0.14 it moved to `trl.generation.vllm_client`.

Import this module BEFORE importing distil_trainer to patch sys.modules.
"""
import sys
import types


def patch_trl_imports() -> None:
    """Insert compatibility aliases into sys.modules so distil_trainer imports work."""

    # trl.models.prepare_peft_model was removed; provide a shim via peft directly
    try:
        import trl.models as _trl_models
        if not hasattr(_trl_models, "prepare_peft_model"):
            from peft import get_peft_model as _get_peft_model

            def _prepare_peft_model(model, peft_config, **kwargs):
                return _get_peft_model(model, peft_config)

            _trl_models.prepare_peft_model = _prepare_peft_model
            # Also expose in the utils sub-module for direct imports
            import trl.models.utils as _trl_models_utils
            if not hasattr(_trl_models_utils, "prepare_peft_model"):
                _trl_models_utils.prepare_peft_model = _prepare_peft_model
    except Exception:
        pass

    # trl.extras.vllm_client -> trl.generation.vllm_client
    try:
        import trl.generation.vllm_client as _real_vllm_client
        # Create a fake module at the old path
        fake_mod = types.ModuleType("trl.extras.vllm_client")
        fake_mod.VLLMClient = _real_vllm_client.VLLMClient
        sys.modules["trl.extras.vllm_client"] = fake_mod
    except (ImportError, AttributeError):
        # vLLM client not available; create a stub so import doesn't crash
        fake_mod = types.ModuleType("trl.extras.vllm_client")

        class _VLLMClientStub:
            def __init__(self, *a, **kw):
                raise RuntimeError(
                    "VLLMClient is not available in this TRL install. "
                    "Ensure use_vllm=False or install a compatible TRL version."
                )
        fake_mod.VLLMClient = _VLLMClientStub
        sys.modules["trl.extras.vllm_client"] = fake_mod

    # Also patch trl.models.utils._ForwardRedirection if it moved
    try:
        import trl.models.utils as _models_utils
        if not hasattr(_models_utils, "_ForwardRedirection"):
            # Provide a no-op stub
            class _ForwardRedirectionStub:
                pass
            _models_utils._ForwardRedirection = _ForwardRedirectionStub
    except ImportError:
        pass
