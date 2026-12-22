#!/bin/bash
# The RAM cases still missing, then three like-for-like rounds of every model.
cd "$(dirname "$0")"; R=results; : "${ROCM_WHEELS:?set ROCM_WHEELS}"
M=$(python3 -c "import json;print(json.load(open('$R/models.json'))[0]['gguf'])")
python3 -u ramlimit.py $R/ramlimit.jsonl "$M" "${M/00001-of-00002/00002-of-00002}"
python3 -u full.py $R/full.jsonl $R/full-models.json --rounds 3
echo DONE
