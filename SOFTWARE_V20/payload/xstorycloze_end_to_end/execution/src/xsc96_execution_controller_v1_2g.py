"""v1.2g schema-corrected facade over v1.2f execution controller.

The A execution payload's `display.presented_gold_index` is externally
one-based (1=A, 2=B).  Internal renderer/scorer labels are zero-based.
"""
from __future__ import annotations
from typing import Any,Mapping
import xsc96_execution_controller_v1_2f as _base

def candidates(row:Mapping[str,Any])->tuple[str,str,int]:
 _base.require(isinstance(row.get('candidate1'),str) and isinstance(row.get('candidate2'),str),'payload candidate invalid')
 answer=int(row.get('official_answer'));_base.require(answer in (1,2),'official label invalid')
 display=row.get('display');_base.require(isinstance(display,Mapping),'display missing')
 order=display.get('display_candidate_order');presented_one_based=int(display.get('presented_gold_index'))
 _base.require(order in ([1,2],[2,1]) and presented_one_based in (1,2),'display metadata invalid')
 internal_gold=presented_one_based-1
 expected_one_based=answer if order==[1,2] else 3-answer
 _base.require(presented_one_based==expected_one_based,'official/display sign mismatch')
 pair=(str(row['candidate1']),str(row['candidate2'])) if order==[1,2] else (str(row['candidate2']),str(row['candidate1']))
 return pair[0],pair[1],internal_gold

# The base stage functions resolve this name from their own global dict; patch it
# before exporting the real runtime entry points, while retaining v1.2f bytes.
_base.candidates=candidates
stage1=_base.stage1
stage2=_base.stage2
context=_base.context
receiver=_base.receiver
sender_messages=_base.sender_messages
frozen_path_set=_base.frozen_path_set
