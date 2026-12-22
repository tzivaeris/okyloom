#!/bin/bash
# The full benchmark: speed of every model on Okyloom and Ollama, then the RAM-limit sweep on Mistral 5 Nano.
cd "$(dirname "$0")"; R=results
export ROCM_WHEELS=${ROCM_WHEELS:?set ROCM_WHEELS}
python3 -u speed.py $R/speed.jsonl $R/models.json
M=$(python3 -c "import json;print(json.load(open('$R/models.json'))[0]['gguf'])")
python3 -u ramlimit.py $R/ramlimit.jsonl "$M" "${M/00001-of-00002/00002-of-00002}"
echo DONE
