#!/usr/bin/env bash
# 2-step anchor fixtures: re-run the dump tools at 2 steps against the rendered anchors,
# writing straight into tests/fixtures. Every dump validates its in-process terminal
# latent bitwise against the server render before writing, so a diverged run cannot
# become a fixture.
set -e
cd ~/repos/ComfyUI-ref
PY=~/apps/ComfyUI/venv214/bin/python
D=/home/yliu/repos/draw.cpp/tools/align
A=~/repos/ComfyUI-ref/anchors
AO=~/repos/ComfyUI-ref/anchors_o1
export CUDA_VISIBLE_DEVICES=0
echo "=== klein dev t2i $(date +%H:%M:%S)"
$PY $D/dump_flux3.py --steps 2 --anchor $A/klein_ref_s7_2step.safetensors
echo "=== klein base t2i $(date +%H:%M:%S)"
$PY $D/dump_flux3.py --steps 2 --base --anchor $A/klein_base_ref_s7_2step.safetensors --anchor-png $A/klein_base_ref_s7_2step.png
echo "=== klein base i2i $(date +%H:%M:%S)"
$PY $D/dump_flux3.py --steps 2 --base --i2i --anchor $A/klein_base_i2i_s7_2step.safetensors --anchor-png $A/klein_base_i2i_s7_2step.png
echo "=== klein dev i2i $(date +%H:%M:%S)"
$PY $D/dump_flux3_i2i.py --steps 2
echo "=== flux2 vae decode stages over the 2-step t2i anchor $(date +%H:%M:%S)"
$PY $D/dump_flux2_vae.py --anchor-png $A/klein_ref_s7_2step.png \
  --anchor-latent $A/klein_ref_s7_2step.safetensors \
  --api $D/anchor_api/klein_dev_t2i_api.json
echo "=== o1 t2i $(date +%H:%M:%S)"
$PY $D/dump_o1.py --steps 2 --size 1024 --anchor $AO/o1_int8_s7_2step.latent --anchor-png $AO/o1_int8_s7_2step.png
echo "=== o1 i2i $(date +%H:%M:%S)"
$PY $D/dump_o1_i2i.py --steps 2 --anchor $AO/o1_i2i_int8_s7_2step.latent --anchor-png $AO/o1_i2i_int8_s7_2step.png
echo "=== qwen t2i $(date +%H:%M:%S)"
cd ~/apps/ComfyUI
$PY /home/yliu/repos/draw.cpp/tools/align/dump_sample.py --steps 2 --runs 1
echo "=== qwen ref i2i $(date +%H:%M:%S)"
$PY /home/yliu/repos/draw.cpp/tools/align/dump_sample.py --steps 2 --runs 1 --ref
echo "=== ALL DUMPS DONE $(date +%H:%M:%S)"
