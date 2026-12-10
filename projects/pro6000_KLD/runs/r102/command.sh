set -euo pipefail
cd "$HOME/rsi-pro6000-kld"
mkdir r102
root="$PWD"
image=sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57
docker run --rm --network none --cpus 1 --entrypoint python3   -v "$root/audit_decode_binary.py:/audit_decode_binary.py:ro"   -v "$root/r90:/r90:ro" -v "$root/r99:/r99:ro" -v "$root/r100:/r100:ro"   "$image" /audit_decode_binary.py /r90/cooperative_decode.so /r99/cooperative_decode.so /r100/cooperative_decode.so   > r102/sass.json 2>r102/stderr.log
