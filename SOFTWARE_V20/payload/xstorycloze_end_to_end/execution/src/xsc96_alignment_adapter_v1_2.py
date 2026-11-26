"""Thin hash-bound adapter over the frozen E3 fit and D1 odd operator."""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
from typing import Any, Mapping
import numpy as np

E3_SHA = "56d2cd9ac5b96c3b5133aec8440fbec7f6f061e826c375d3b67cb55cd21b2a8c"
ODD_SHA = "d807e8f6e3cf25f51d83c12f33d41ffa545d5e75d687defafcb051380b0684ab"

def require(ok: bool, message: str) -> None:
    if not ok: raise RuntimeError(message)

def sha256_file(path: Path) -> str:
    import hashlib
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def load_hash_bound(path: Path, expected: str, name: str) -> Any:
    require(path.is_file() and sha256_file(path)==expected, f"{name} source missing or drifted")
    spec=importlib.util.spec_from_file_location(name,path); require(spec is not None and spec.loader is not None,"cannot load source")
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module; spec.loader.exec_module(module); return module

def load_bound_sources(e3_path: Path, odd_path: Path) -> tuple[Any,Any]:
    e3=load_hash_bound(e3_path,E3_SHA,"xsc96_e3_core")
    odd=load_hash_bound(odd_path,ODD_SHA,"xsc96_odd_operator")
    for name in ("AlignmentConfig","fit_fixed_rank_gcca","state_to_arrays","array_bundle_sha256"):
        require(hasattr(e3,name),f"E3 source API missing {name}")
    for name in ("encode_view_odd","decode_view_odd","mapped_antisymmetric_odd"):
        require(hasattr(odd,name),f"odd source API missing {name}")
    return e3,odd

def fit_cohort(e3: Any, views: Mapping[str,np.ndarray], cohort_models: tuple[str,str,str]) -> tuple[dict[str,Any],dict[str,np.ndarray],str]:
    names=tuple(f"{depth}__{model}" for model in cohort_models for depth in ("T1","T2"))
    require(set(views)==set(names),"formation views must be exactly T1/T2 x three cohort models")
    config=e3.AlignmentConfig()
    require(config.shared_rank==2,"AlignmentConfig default rank drifted")
    state=e3.fit_fixed_rank_gcca({n:np.asarray(views[n],dtype=np.float64) for n in names},config)
    arrays=e3.state_to_arrays(state); return state,arrays,e3.array_bundle_sha256(arrays)

def formation_target_norm(receiver_t2_b_minus_a: np.ndarray) -> float:
    x=np.asarray(receiver_t2_b_minus_a,dtype=np.float64); require(x.ndim==2 and x.shape[0]==256,"target norm needs 256 formation deltas")
    norms=np.linalg.norm(x,axis=1); require(np.isfinite(norms).all() and np.all(norms>1e-12),"formation norms invalid")
    return float(np.median(norms))

def map_complete_direction(odd: Any,state:Mapping[str,Any],sender:str,receiver:str,b_minus_a:np.ndarray,target_norm:float)->np.ndarray:
    mapped=odd.mapped_antisymmetric_odd(state,sender,receiver,np.asarray(b_minus_a,dtype=np.float64),float(target_norm))
    reverse=odd.mapped_antisymmetric_odd(state,sender,receiver,-np.asarray(b_minus_a,dtype=np.float64),float(target_norm))
    require(np.array_equal(reverse,-mapped),"exact oddness failed")
    return np.asarray(mapped,dtype=np.float32)
