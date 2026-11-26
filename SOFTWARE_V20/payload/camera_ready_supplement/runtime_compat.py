"""Portable path adapter for the executed Python 3.12 / Transformers 5 runtime.

This preserves the tokenizer-return and Gemma-layer compatibility repairs;
it does not alter hidden-state extraction, model dtype, transport or scoring.
"""
from __future__ import annotations
from collections.abc import Mapping
import importlib.util
import os
from pathlib import Path, PurePosixPath
import sys


def install(execution_root, model_root):
    os.environ['TORCHDYNAMO_DISABLE'] = '1'
    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    os.environ['IICP_FROZEN_CHAT_DATE'] = '02 Aug 2026'
    sys.path.insert(0, str(Path(execution_root) / 'src'))
    import transformers
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    if transformers.__version__ != '5.10.2':
        raise RuntimeError('This adapter requires Transformers 5.10.2')
    if not getattr(PreTrainedTokenizerBase, '_xsc_list_compat', False):
        original = PreTrainedTokenizerBase.apply_chat_template

        def apply_chat_template(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            if kwargs.get('tokenize', True) and isinstance(result, Mapping):
                if 'input_ids' not in result:
                    raise RuntimeError('tokenized chat template mapping lacks input_ids')
                result = result['input_ids']
            return result

        PreTrainedTokenizerBase.apply_chat_template = apply_chat_template
        PreTrainedTokenizerBase._xsc_list_compat = True
    import xsc96_execution_controller_v1_2f as base

    def import_runtime(runtime_root):
        runtime_root = Path(runtime_root)
        sys.path.insert(0, str(runtime_root.parent))
        import iicp.model_interface as model_interface
        from iicp import hf_adapter
        model_interface.MODEL_ROOT = PurePosixPath(str(Path(model_root).resolve()))
        if not getattr(hf_adapter, '_xsc_layer_compat', False):
            original_layers = hf_adapter.transformer_layers

            def transformer_layers(model):
                try:
                    return original_layers(model)
                except TypeError as original_error:
                    outer = getattr(model, 'model', None)
                    language_model = getattr(outer, 'language_model', None)
                    layers = getattr(language_model, 'layers', None)
                    if layers is None:
                        raise original_error
                    return layers

            hf_adapter.transformer_layers = transformer_layers
            hf_adapter._xsc_layer_compat = True
        import iicp.latent_channel as latent
        name = 'xsc_anchor_registered_public_runtime'
        if name in sys.modules:
            return latent, sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, runtime_root / 'anchor_free_depth_delta.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('anchor import unavailable')
        anchor = importlib.util.module_from_spec(spec)
        sys.modules[name] = anchor
        try:
            spec.loader.exec_module(anchor)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return latent, anchor

    base.import_runtime = import_runtime

