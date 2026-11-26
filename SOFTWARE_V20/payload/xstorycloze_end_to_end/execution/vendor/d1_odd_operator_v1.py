#!/usr/bin/env python3
"""Exact mean-free odd B3/E4 transfer operator for frozen alignment states."""
from __future__ import annotations
from typing import Any, Mapping
import numpy as np

def require(value: bool, message: str) -> None:
    if not value: raise RuntimeError(message)

def encode_view_odd(state: Mapping[str, Any], view_name: str, values: np.ndarray) -> np.ndarray:
    require(view_name in state["views"], f"unknown view: {view_name}")
    view=state["views"][view_name]; matrix=np.asarray(values,dtype=np.float64); mean=np.asarray(view["mean"],dtype=np.float64); components=np.asarray(view["components"],dtype=np.float64); scales=np.asarray(view["scales"],dtype=np.float64); encoder=np.asarray(view["encoder"],dtype=np.float64)
    require(matrix.ndim==2 and matrix.shape[1]==mean.shape[0],"view values have wrong width")
    result=((matrix@components)/scales[None,:])@encoder
    require(np.isfinite(result).all(),"odd encoded view is nonfinite"); return result.astype(np.float32)

def decode_view_odd(state: Mapping[str, Any], view_name: str, latent: np.ndarray) -> np.ndarray:
    require(view_name in state["views"],f"unknown view: {view_name}")
    values=np.asarray(latent,dtype=np.float64); decoder=np.asarray(state["views"][view_name]["decoder"],dtype=np.float64)
    require(values.ndim==2 and values.shape[1]==int(state["shared_rank"]),"latent rank mismatch")
    result=values@decoder; require(np.isfinite(result).all(),"odd decoded view is nonfinite"); return result.astype(np.float32)

def rescale_rows(values: np.ndarray,target_norm: float)->np.ndarray:
    matrix=np.asarray(values,dtype=np.float64); norms=np.linalg.norm(matrix,axis=1); require(np.all(norms>1e-12),"mapped residual collapsed"); return (matrix*(float(target_norm)/norms)[:,None]).astype(np.float32)

def mapped_antisymmetric_odd(state: Mapping[str,Any],sender:str,receiver:str,sender_values:np.ndarray,target_norm:float)->np.ndarray:
    latent=encode_view_odd(state,f"T2__{sender}",sender_values); positive=decode_view_odd(state,f"T2__{receiver}",latent); negative=decode_view_odd(state,f"T2__{receiver}",-latent)
    return rescale_rows(0.5*(positive.astype(np.float64)-negative.astype(np.float64)),target_norm)
