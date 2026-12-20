#!/bin/bash
set -eu
# Keep the established shapes with cached DeepGEMM builds separate from new sizes.
python3 cuda/k28/bench.py \
    nn:128x128x128,nn:256x256x256,nn:512x512x512,nt:128x1536x24576,nt:128x512x32768,nn:300x200x520,nn:4096x4096x4096 \
    methods=k27,k28,lt,blas,dg
python3 cuda/k28/bench.py \
    nn:128x512x2048,nn:192x248x384,nn:384x400x576,nn:512x384x1024,nn:768x256x768,nn:640x320x864,nt:128x1024x20480,nt:128x1280x23040,nt:256x1536x12288,nt:256x1152x11520,nt:128x768x30720,nt:256x768x15360 \
    methods=k27,k28,lt,blas
